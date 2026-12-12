"""Phase 4B: DynComp-GNN Core Inductive Spatio-Temporal Multi-Quantile Model.

Architecture:
  - Inductive, edge-aware spatial encoder: GATv2Conv (default) or Edge-Conditioned GraphSAGE
  - Temporal GRU fusion over strictly as-of-t historical node representations
  - Non-crossing multi-quantile head (q05, q50, q95) anchored on current_log_price
  - Memory-safe mini-batch training via make_neighbor_loader + MLflow tracking
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, MessagePassing

from src.eval.metrics import evaluate_predictions
from src.gold.dca_graph import make_neighbor_loader
from src.silver.rdss_sentiment import resolve_torch_device
from src.utils.io import configure_mlflow, load_yaml, set_global_seed, write_parquet_df


class MultiQuantilePinballLoss(nn.Module):
    """Mean multi-quantile pinball loss over quantiles e.g. [0.05, 0.50, 0.95]."""

    def __init__(self, quantiles: list[float] | tuple[float, ...] = (0.05, 0.50, 0.95)) -> None:
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # preds: [B, Q], target: [B]
        diff = target.unsqueeze(-1) - preds
        q = self.quantiles.unsqueeze(0)
        loss = torch.maximum(q * diff, (q - 1.0) * diff)
        return loss.mean()


class EdgeConditionedSAGEConv(MessagePassing):
    """Inductive edge-conditioned GraphSAGE layer using learned edge gates."""

    def __init__(self, in_channels: int, out_channels: int, edge_dim: int, dropout: float = 0.15):
        super().__init__(aggr="mean")
        self.lin_self = nn.Linear(in_channels, out_channels)
        self.lin_nbr = nn.Linear(in_channels, out_channels)
        self.edge_gate = nn.Sequential(
            nn.Linear(edge_dim, out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels, out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return self.lin_self(x) + out

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        gate = self.edge_gate(edge_attr)
        return gate * self.lin_nbr(x_j)


class NonCrossingQuantileHead(nn.Module):
    """Outputs strictly monotonic (q05, q50, q95) anchored on current_log_price."""

    def __init__(self, in_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim // 2, 3),
        )
        # Initialize residual median delta near 0 and quantile half-widths to ~0.35 log-units
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([0.0, -0.7, -0.7]))

    def forward(self, h: torch.Tensor, current_log_price: torch.Tensor) -> torch.Tensor:
        raw = self.net(h)
        q50 = current_log_price + raw[:, 0]
        lo_offset = F.softplus(raw[:, 1]) + 1e-4
        hi_offset = F.softplus(raw[:, 2]) + 1e-4
        q05 = q50 - lo_offset
        q95 = q50 + hi_offset
        return torch.stack([q05, q50, q95], dim=-1)


class DynCompGNN(nn.Module):
    """Inductive Edge-Aware Spatial GNN (GATv2 / Edge-SAGE) + Temporal GRU + Multi-Quantile Head."""

    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        gat_heads: int = 4,
        dropout: float = 0.15,
        gru_hidden_dim: int = 64,
        gru_layers: int = 1,
        encoder_type: str = "gatv2",
        use_gru: bool = True,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type.lower()
        self.use_gru = bool(use_gru)
        self.hidden_dim = int(hidden_dim)

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.drop = nn.Dropout(dropout)

        for _ in range(num_layers):
            if self.encoder_type == "gatv2":
                assert hidden_dim % gat_heads == 0, "hidden_dim must be divisible by gat_heads"
                self.convs.append(
                    GATv2Conv(
                        in_channels=hidden_dim,
                        out_channels=hidden_dim // gat_heads,
                        heads=gat_heads,
                        edge_dim=edge_dim,
                        dropout=dropout,
                        add_self_loops=True,
                    )
                )
            elif self.encoder_type == "sage":
                self.convs.append(
                    EdgeConditionedSAGEConv(
                        in_channels=hidden_dim,
                        out_channels=hidden_dim,
                        edge_dim=edge_dim,
                        dropout=dropout,
                    )
                )
            else:
                raise ValueError(f"Unsupported encoder_type: {encoder_type}")
            self.norms.append(nn.LayerNorm(hidden_dim))

        if self.use_gru:
            self.hist_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=gru_hidden_dim,
                num_layers=gru_layers,
                batch_first=True,
                dropout=dropout if gru_layers > 1 else 0.0,
            )
            self.temporal_proj = (
                nn.Linear(gru_hidden_dim, hidden_dim)
                if gru_hidden_dim != hidden_dim
                else nn.Identity()
            )
            self.temporal_norm = nn.LayerNorm(hidden_dim)

        self.head = NonCrossingQuantileHead(hidden_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        current_log_price: torch.Tensor,
        x_prev: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        h = self.input_proj(x)
        for conv, norm in zip(self.convs, self.norms):
            h_msg = conv(h, edge_index, edge_attr)
            h = norm(h + self.drop(F.gelu(h_msg)))

        # Slice down to seed target nodes [0 .. batch_size - 1] before GRU + quantile head
        if batch_size is not None:
            h_seed = h[:batch_size]
            curr_seed = current_log_price[:batch_size]
            x_prev_seed = x_prev[:batch_size] if x_prev is not None else None
            has_prev_seed = has_prev[:batch_size] if has_prev is not None else None
        else:
            h_seed = h
            curr_seed = current_log_price
            x_prev_seed = x_prev
            has_prev_seed = has_prev

        if self.use_gru:
            if x_prev_seed is not None and has_prev_seed is not None:
                h_prev = self.hist_proj(x_prev_seed) * has_prev_seed.unsqueeze(-1).float()
                seq = torch.stack([h_prev, h_seed], dim=1)  # [B, 2, H]
            else:
                seq = h_seed.unsqueeze(1)  # [B, 1, H]
            gru_out, _ = self.gru(seq)
            h_fused = self.temporal_norm(h_seed + self.drop(self.temporal_proj(gru_out[:, -1, :])))
        else:
            h_fused = h_seed

        return self.head(h_fused, curr_seed)


def select_edge_features(edge_attr: torch.Tensor, edge_mode: str = "full") -> torch.Tensor:
    """Slice edge_attr according to ablation mode.

    Gold edge_attr columns:
      0: w_dca, 1: geo_kernel, 2: psi_struct, 3: sent_affinity,
      4: signed_sentiment_gap, 5: signed_log_price_gap, 6: signed_rating_gap
    """
    if edge_mode == "full":
        return edge_attr
    if edge_mode == "symmetric":
        return edge_attr[:, :4].contiguous()
    if edge_mode == "geo_struct":
        geo_struct_w = (edge_attr[:, 1] * edge_attr[:, 2]).unsqueeze(-1)
        return torch.cat([geo_struct_w, edge_attr[:, 1:3]], dim=-1).contiguous()
    if edge_mode == "static_geo":
        return edge_attr[:, 1:2].contiguous()
    raise ValueError(f"Unknown edge_mode: {edge_mode}")


def load_graph_with_history(
    graphs_dir: Path,
    snapshot_date: str,
    scope: str,
    prev_snapshot_date: str | None = None,
    edge_mode: str = "full",
) -> Data:
    """Load a serialized Gold PyG graph and attach strictly as-of-t prior node features (x_prev)."""
    path = graphs_dir / f"graph_{snapshot_date}_{scope}.pt"
    data: Data = torch.load(path, weights_only=False)
    data = copy.copy(data)
    data.edge_attr = select_edge_features(data.edge_attr, edge_mode=edge_mode)

    num_nodes, num_feats = data.x.shape
    x_prev = torch.zeros((num_nodes, num_feats), dtype=torch.float32)
    has_prev = torch.zeros(num_nodes, dtype=torch.bool)

    if prev_snapshot_date is not None:
        assert prev_snapshot_date < snapshot_date, (
            f"Temporal leakage: prev_snapshot_date {prev_snapshot_date} >= {snapshot_date}"
        )
        prev_path = graphs_dir / f"graph_{prev_snapshot_date}_{scope}.pt"
        if prev_path.exists():
            prev_data: Data = torch.load(prev_path, weights_only=False)
            prev_ids = prev_data.listing_id.numpy()
            prev_lookup = {int(lid): idx for idx, lid in enumerate(prev_ids)}
            cur_ids = data.listing_id.numpy()

            cur_matched_idx = []
            prev_matched_idx = []
            for cur_idx, lid in enumerate(cur_ids):
                p_idx = prev_lookup.get(int(lid))
                if p_idx is not None:
                    cur_matched_idx.append(cur_idx)
                    prev_matched_idx.append(p_idx)

            if cur_matched_idx:
                cur_t = torch.tensor(cur_matched_idx, dtype=torch.long)
                prev_t = torch.tensor(prev_matched_idx, dtype=torch.long)
                x_prev[cur_t] = prev_data.x[prev_t]
                has_prev[cur_t] = True

    data.x_prev = x_prev
    data.has_prev = has_prev
    return data


def _attach_history_to_batch(batch: Data, full_data: Data) -> tuple[torch.Tensor, torch.Tensor]:
    """Retrieve x_prev and has_prev for sampled nodes in a mini-batch."""
    n_id = batch.n_id
    return full_data.x_prev[n_id], full_data.has_prev[n_id]


@torch.no_grad()
def predict_graph_quantiles(
    model: nn.Module,
    data: Data,
    node_mask: torch.Tensor,
    num_neighbors: list[int],
    batch_size: int,
    device: str,
    seed: int = 42,
) -> tuple[pd.DataFrame, float]:
    """Run mini-batch inductive inference on masked nodes and return predictions + latency (s)."""
    model.eval()
    loader = make_neighbor_loader(
        data=data,
        num_neighbors=num_neighbors,
        input_nodes=node_mask,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
    )

    t0 = time.perf_counter()
    preds_list: list[np.ndarray] = []
    y_log_list: list[np.ndarray] = []
    y_gbp_list: list[np.ndarray] = []
    lid_list: list[np.ndarray] = []
    cal_list: list[np.ndarray] = []

    for batch in loader:
        bs = int(batch.batch_size)
        x_prev_b, has_prev_b = _attach_history_to_batch(batch, data)
        out = model(
            x=batch.x.to(device),
            edge_index=batch.edge_index.to(device),
            edge_attr=batch.edge_attr.to(device),
            current_log_price=batch.current_log_price.to(device),
            x_prev=x_prev_b.to(device),
            has_prev=has_prev_b.to(device),
            batch_size=bs,
        )
        preds_list.append(out.cpu().numpy())
        y_log_list.append(batch.y[:bs].cpu().numpy())
        y_gbp_list.append(batch.y_price[:bs].cpu().numpy())
        lid_list.append(batch.listing_id[:bs].cpu().numpy())
        seed_global = batch.n_id[:bs]
        cal_list.append(data.conformal_cal_mask[seed_global].cpu().numpy())

    elapsed = time.perf_counter() - t0
    preds_log = np.vstack(preds_list) if preds_list else np.zeros((0, 3), dtype=np.float32)
    y_log = np.concatenate(y_log_list) if y_log_list else np.zeros(0, dtype=np.float32)
    y_gbp = np.concatenate(y_gbp_list) if y_gbp_list else np.zeros(0, dtype=np.float32)
    lids = np.concatenate(lid_list) if lid_list else np.zeros(0, dtype=np.int64)
    cals = np.concatenate(cal_list) if cal_list else np.zeros(0, dtype=bool)

    # Clip log-price predictions conservatively before expm1 to avoid float overflow
    preds_log_clipped = np.clip(preds_log, 0.0, 10.0)
    preds_gbp = np.expm1(preds_log_clipped)

    df_pred = pd.DataFrame(
        {
            "listing_id": lids,
            "snapshot_date": str(data.snapshot_date),
            "conformal_cal_mask": cals.astype(bool),
            "y_true_gbp": y_gbp.astype(np.float64),
            "y_true_log": y_log.astype(np.float64),
            "pred_q05_log": preds_log[:, 0].astype(np.float64),
            "pred_q50_log": preds_log[:, 1].astype(np.float64),
            "pred_q95_log": preds_log[:, 2].astype(np.float64),
            "pred_q05_gbp": preds_gbp[:, 0].astype(np.float64),
            "pred_q50_gbp": preds_gbp[:, 1].astype(np.float64),
            "pred_q95_gbp": preds_gbp[:, 2].astype(np.float64),
        }
    )
    return df_pred, elapsed


def _subsample_mask(mask: torch.Tensor, max_nodes: int | None, seed: int = 42) -> torch.Tensor:
    if max_nodes is None or int(mask.sum().item()) <= max_nodes:
        return mask
    idx = torch.nonzero(mask, as_tuple=False).view(-1).numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(idx, size=max_nodes, replace=False)
    new_mask = torch.zeros_like(mask)
    new_mask[torch.from_numpy(chosen)] = True
    return new_mask


def train_and_evaluate_dyncomp_gnn(
    pipeline_config_path: str | Path,
    model_config_path: str | Path,
    encoder_type: str | None = None,
    edge_mode: str = "full",
    use_gru: bool = True,
    run_name: str | None = None,
    epochs_override: int | None = None,
    max_train_nodes: int | None = None,
    device_override: str | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train DynComp-GNN via NeighborLoader mini-batches, evaluate on Fold-0, and log to MLflow."""
    t_total = time.perf_counter()
    pipeline_cfg = load_yaml(pipeline_config_path)
    model_cfg = load_yaml(model_config_path)
    seed = set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    gold_dir = Path(pipeline_cfg.get("paths", {}).get("gold_dir", "data/gold"))
    graphs_dir = gold_dir / "graphs"
    pred_dir = gold_dir / "predictions"
    ckpt_dir = gold_dir / "checkpoints"
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with (gold_dir / "splits.json").open("r", encoding="utf-8") as fh:
        splits_meta = json.load(fh)
    fold0 = splits_meta["folds"][0]
    train_snap = fold0["train_transitions"][-1][0]
    test_snap = fold0["test_transitions"][0][0]
    all_priced = splits_meta["priced_snapshots"]
    train_prev_snap = (
        all_priced[all_priced.index(train_snap) - 1]
        if all_priced.index(train_snap) > 0
        else None
    )
    test_prev_snap = (
        all_priced[all_priced.index(test_snap) - 1]
        if all_priced.index(test_snap) > 0
        else None
    )

    gnn_cfg = model_cfg.get("dyncomp_gnn", {})
    enc = (encoder_type or gnn_cfg.get("encoder_type", "gatv2")).lower()
    hidden_dim = int(gnn_cfg.get("hidden_dim", 64))
    num_layers = int(gnn_cfg.get("num_layers", 2))
    gat_heads = int(gnn_cfg.get("gat_heads", 4))
    dropout = float(gnn_cfg.get("dropout", 0.15))
    gru_hidden_dim = int(gnn_cfg.get("gru_hidden_dim", 64))
    gru_layers = int(gnn_cfg.get("gru_layers", 1))
    quantiles = list(gnn_cfg.get("quantiles", [0.05, 0.50, 0.95]))

    loader_cfg = gnn_cfg.get("neighbor_loader", {})
    num_neighbors = [int(k) for k in loader_cfg.get("num_neighbors", [15, 10])]
    batch_size = int(loader_cfg.get("batch_size", 1024))

    train_cfg = gnn_cfg.get("training", {})
    lr = float(train_cfg.get("lr", 0.001))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    epochs = int(epochs_override or (3 if smoke else train_cfg.get("epochs", 50)))
    patience = int(train_cfg.get("early_stopping_patience", 8))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))

    if smoke and max_train_nodes is None:
        max_train_nodes = 4096

    device = resolve_torch_device(device_override or "auto")
    tag = run_name or f"dyncomp_gnn_{enc}_{edge_mode}{'_nogru' if not use_gru else ''}"
    if smoke:
        tag = f"{tag}_smoke"

    # Load strictly isolated spatial graphs
    train_graph = load_graph_with_history(
        graphs_dir, train_snap, scope="indomain", prev_snapshot_date=train_prev_snap, edge_mode=edge_mode
    )
    test_indomain_graph = load_graph_with_history(
        graphs_dir, test_snap, scope="indomain", prev_snapshot_date=test_prev_snap, edge_mode=edge_mode
    )
    test_zeroshot_graph = load_graph_with_history(
        graphs_dir, test_snap, scope="zeroshot", prev_snapshot_date=test_prev_snap, edge_mode=edge_mode
    )

    train_mask = _subsample_mask(train_graph.train_mask, max_train_nodes, seed=seed)
    val_mask = _subsample_mask(train_graph.val_mask, 2048 if smoke else None, seed=seed)

    model = DynCompGNN(
        in_dim=int(train_graph.x.shape[1]),
        edge_dim=int(train_graph.edge_attr.shape[1]),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        gat_heads=gat_heads,
        dropout=dropout,
        gru_hidden_dim=gru_hidden_dim,
        gru_layers=gru_layers,
        encoder_type=enc,
        use_gru=use_gru,
    ).to(device)

    criterion = MultiQuantilePinballLoss(quantiles=quantiles).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = make_neighbor_loader(
        data=train_graph,
        num_neighbors=num_neighbors,
        input_nodes=train_mask,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    configure_mlflow(pipeline_cfg)
    print(
        f"\n=== Training {tag} on device='{device}' "
        f"(train={int(train_mask.sum()):,}, val={int(val_mask.sum()):,}, "
        f"epochs={epochs}, edge_dim={train_graph.edge_attr.shape[1]}) ==="
    )

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_no_improve = 0
    t_train_start = time.perf_counter()

    with mlflow.start_run(run_name=tag) as run:
        mlflow.log_params(
            {
                "model_family": "dyncomp_gnn",
                "run_tag": tag,
                "encoder_type": enc,
                "edge_mode": edge_mode,
                "use_gru": use_gru,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "gat_heads": gat_heads,
                "dropout": dropout,
                "gru_hidden_dim": gru_hidden_dim,
                "batch_size": batch_size,
                "num_neighbors": str(num_neighbors),
                "lr": lr,
                "weight_decay": weight_decay,
                "epochs": epochs,
                "device": device,
                "smoke": smoke,
                "seed": seed,
                "train_nodes": int(train_mask.sum().item()),
            }
        )

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss_sum = 0.0
            epoch_count = 0

            for batch in train_loader:
                bs = int(batch.batch_size)
                x_prev_b, has_prev_b = _attach_history_to_batch(batch, train_graph)
                optimizer.zero_grad(set_to_none=True)

                preds = model(
                    x=batch.x.to(device),
                    edge_index=batch.edge_index.to(device),
                    edge_attr=batch.edge_attr.to(device),
                    current_log_price=batch.current_log_price.to(device),
                    x_prev=x_prev_b.to(device),
                    has_prev=has_prev_b.to(device),
                    batch_size=bs,
                )
                target = batch.y[:bs].to(device)
                loss = criterion(preds, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

                epoch_loss_sum += float(loss.item()) * bs
                epoch_count += bs

            scheduler.step()
            train_loss = epoch_loss_sum / max(epoch_count, 1)

            val_df, _ = predict_graph_quantiles(
                model, train_graph, val_mask, num_neighbors, batch_size, device, seed=seed
            )
            val_metrics = evaluate_predictions(
                val_df["y_true_gbp"].to_numpy(),
                val_df["pred_q50_gbp"].to_numpy(),
                val_df["pred_q05_gbp"].to_numpy(),
                val_df["pred_q95_gbp"].to_numpy(),
                prefix="val",
            )
            val_loss = val_metrics["val_pinball_mean_log"]

            mlflow.log_metrics(
                {
                    "train_pinball_log": train_loss,
                    "val_pinball_log": val_loss,
                    "val_wape": val_metrics["val_wape"],
                    "val_mae": val_metrics["val_mae"],
                },
                step=epoch,
            )

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs or epochs_no_improve == 0:
                print(
                    f"  Epoch {epoch:02d}/{epochs:02d} | train_pinball={train_loss:.5f} | "
                    f"val_pinball={val_loss:.5f} | val_WAPE={val_metrics['val_wape']*100:.2f}% | "
                    f"val_MAE=£{val_metrics['val_mae']:.2f}"
                )

            if epochs_no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (best epoch={best_epoch}).")
                break

        train_elapsed = time.perf_counter() - t_train_start
        model.load_state_dict(best_state)

        # Save model checkpoint
        ckpt_path = ckpt_dir / f"{tag}.pt"
        torch.save(
            {
                "state_dict": best_state,
                "config": {
                    "in_dim": int(train_graph.x.shape[1]),
                    "edge_dim": int(train_graph.edge_attr.shape[1]),
                    "hidden_dim": hidden_dim,
                    "num_layers": num_layers,
                    "gat_heads": gat_heads,
                    "dropout": dropout,
                    "gru_hidden_dim": gru_hidden_dim,
                    "gru_layers": gru_layers,
                    "encoder_type": enc,
                    "use_gru": use_gru,
                    "edge_mode": edge_mode,
                },
                "best_epoch": best_epoch,
                "best_val_pinball_log": best_val_loss,
            },
            ckpt_path,
        )

        # Final evaluation on val, test_in_domain (RQ1), and test_zero_shot (RQ2)
        val_pred_df, val_inf_s = predict_graph_quantiles(
            model, train_graph, train_graph.val_mask, num_neighbors, batch_size, device, seed=seed
        )
        val_pred_df["split_role"] = "val"

        id_pred_df, id_inf_s = predict_graph_quantiles(
            model,
            test_indomain_graph,
            test_indomain_graph.test_in_domain_mask,
            num_neighbors,
            batch_size,
            device,
            seed=seed,
        )
        id_pred_df["split_role"] = "test_in_domain"

        zs_pred_df, zs_inf_s = predict_graph_quantiles(
            model,
            test_zeroshot_graph,
            test_zeroshot_graph.test_zero_shot_mask,
            num_neighbors,
            batch_size,
            device,
            seed=seed,
        )
        zs_pred_df["split_role"] = "test_zero_shot"

        all_metrics: dict[str, float] = {}
        all_metrics.update(
            evaluate_predictions(
                val_pred_df["y_true_gbp"].to_numpy(),
                val_pred_df["pred_q50_gbp"].to_numpy(),
                val_pred_df["pred_q05_gbp"].to_numpy(),
                val_pred_df["pred_q95_gbp"].to_numpy(),
                prefix="val",
            )
        )
        all_metrics.update(
            evaluate_predictions(
                id_pred_df["y_true_gbp"].to_numpy(),
                id_pred_df["pred_q50_gbp"].to_numpy(),
                id_pred_df["pred_q05_gbp"].to_numpy(),
                id_pred_df["pred_q95_gbp"].to_numpy(),
                prefix="test_in_domain",
            )
        )
        all_metrics.update(
            evaluate_predictions(
                zs_pred_df["y_true_gbp"].to_numpy(),
                zs_pred_df["pred_q50_gbp"].to_numpy(),
                zs_pred_df["pred_q05_gbp"].to_numpy(),
                zs_pred_df["pred_q95_gbp"].to_numpy(),
                prefix="test_zero_shot",
            )
        )
        all_metrics["train_wall_clock_sec"] = round(train_elapsed, 3)
        all_metrics["infer_in_domain_sec"] = round(id_inf_s, 3)
        all_metrics["infer_ms_per_1k_nodes"] = round(
            (id_inf_s / max(len(id_pred_df), 1)) * 1_000_000.0, 3
        )
        all_metrics["best_epoch"] = float(best_epoch)

        mlflow.log_metrics(all_metrics)

        all_preds = pd.concat([val_pred_df, id_pred_df, zs_pred_df], ignore_index=True)
        pred_path = write_parquet_df(all_preds, pred_dir / f"{tag}.parquet")

        summary = {
            "model": tag,
            "mlflow_run_id": run.info.run_id,
            "checkpoint_path": str(ckpt_path),
            "predictions_path": str(pred_path),
            "elapsed_sec": round(time.perf_counter() - t_total, 2),
            "metrics": all_metrics,
        }
        summary_path = pred_dir / f"{tag}_summary.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        mlflow.log_artifact(str(summary_path))

    print(
        f"[{tag}] DONE ({summary['elapsed_sec']:.1f}s) | "
        f"InDom WAPE={all_metrics['test_in_domain_wape']*100:.2f}%, "
        f"MAE=£{all_metrics['test_in_domain_mae']:.2f}, "
        f"RMSE=£{all_metrics['test_in_domain_rmse']:.2f}, "
        f"Cov90={all_metrics['test_in_domain_coverage']*100:.1f}% | "
        f"ZeroShot WAPE={all_metrics['test_zero_shot_wape']*100:.2f}%, "
        f"MAE=£{all_metrics['test_zero_shot_mae']:.2f}"
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 4B: Train & Evaluate DynComp-GNN")
    parser.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--encoder", choices=["gatv2", "sage"], default=None)
    parser.add_argument(
        "--edge-mode", choices=["full", "symmetric", "geo_struct", "static_geo"], default="full"
    )
    parser.add_argument("--no-gru", action="store_true")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-nodes", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke", action="store_true", help="Fast 3-epoch sample-slice smoke run.")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    train_and_evaluate_dyncomp_gnn(
        pipeline_config_path=args.pipeline_config,
        model_config_path=args.model_config,
        encoder_type=args.encoder,
        edge_mode=args.edge_mode,
        use_gru=not args.no_gru,
        run_name=args.run_name,
        epochs_override=args.epochs,
        max_train_nodes=args.max_train_nodes,
        device_override=args.device,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
