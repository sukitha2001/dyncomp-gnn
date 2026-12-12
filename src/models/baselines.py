"""Phase 4A: Baseline Ladder on Identical Gold Fold-0 Splits with MLflow Tracking.

Implements and evaluates:
  1. Naive: Last-Observed Price, Rolling / Market-Anchor Mean
  2. Linear: Ridge, LASSO (with spatially aggregated neighbor features)
  3. Tabular GBDT: LightGBM (point + multi-quantile), XGBoost (with spatial neighbor features)
  4. Neural Sequence (no graph): LSTM, GRU (multi-quantile pinball loss)
  5. Static Graph: Static GATv2 (static geographic edges only, no RDSS, no GRU)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Lasso, Ridge
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.data import Data
import lightgbm as lgb
import xgboost as xgb

from src.eval.metrics import evaluate_predictions, metrics_summary_table
from src.models.dyncomp_gnn import (
    MultiQuantilePinballLoss,
    NonCrossingQuantileHead,
    load_graph_with_history,
    train_and_evaluate_dyncomp_gnn,
)
from src.silver.rdss_sentiment import resolve_torch_device
from src.utils.io import configure_mlflow, load_yaml, set_global_seed, write_parquet_df


def compute_spatial_neighbor_aggregates(data: Data) -> np.ndarray:
    """Aggregate neighbor features strictly within a single snapshot scope graph (zero leakage).

    Returns an [N, 7] float32 matrix of DCA-weighted neighbor statistics:
      0: mean_w_dca
      1: weighted mean neighbor log_price_gbp (col 0 of data.x)
      2: weighted mean neighbor rdss_score (from feature_names)
      3: weighted mean neighbor cal_booking_pressure_30d
      4: weighted mean signed_sentiment_gap (edge_attr col 4)
      5: weighted mean signed_log_price_gap (edge_attr col 5)
      6: weighted mean signed_rating_gap (edge_attr col 6)
    """
    n = int(data.num_nodes)
    if data.edge_index.shape[1] == 0:
        return np.zeros((n, 7), dtype=np.float32)

    src = data.edge_index[0].numpy()
    dst = data.edge_index[1].numpy()
    e_attr = data.edge_attr.numpy()
    x_np = data.x.numpy()
    feat_names = list(data.feature_names)

    def _fidx(name: str, fallback: int) -> int:
        return feat_names.index(name) if name in feat_names else fallback

    idx_price = _fidx("log_price_gbp", 0)
    idx_rdss = _fidx("rdss_score", 0)
    idx_bp30 = _fidx("cal_booking_pressure_30d", 0)

    w = np.clip(e_attr[:, 0].astype(np.float64), 1e-6, None)
    w_sum = np.bincount(dst, weights=w, minlength=n)
    deg = np.bincount(dst, minlength=n)
    safe_w_sum = np.where(w_sum > 0, w_sum, 1.0)
    safe_deg = np.where(deg > 0, deg, 1.0)

    mean_w = w_sum / safe_deg
    nbr_price = np.bincount(dst, weights=w * x_np[src, idx_price], minlength=n) / safe_w_sum
    nbr_rdss = np.bincount(dst, weights=w * x_np[src, idx_rdss], minlength=n) / safe_w_sum
    nbr_bp30 = np.bincount(dst, weights=w * x_np[src, idx_bp30], minlength=n) / safe_w_sum

    if e_attr.shape[1] >= 7:
        gap_sent = np.bincount(dst, weights=w * e_attr[:, 4], minlength=n) / safe_w_sum
        gap_price = np.bincount(dst, weights=w * e_attr[:, 5], minlength=n) / safe_w_sum
        gap_rating = np.bincount(dst, weights=w * e_attr[:, 6], minlength=n) / safe_w_sum
    else:
        gap_sent = np.zeros(n, dtype=np.float64)
        gap_price = np.zeros(n, dtype=np.float64)
        gap_rating = np.zeros(n, dtype=np.float64)

    return np.column_stack(
        [mean_w, nbr_price, nbr_rdss, nbr_bp30, gap_sent, gap_price, gap_rating]
    ).astype(np.float32)


def _extract_tabular_bundle(
    data: Data,
    mask: torch.Tensor,
    spatial_aggs: np.ndarray,
) -> dict[str, np.ndarray]:
    idx = torch.nonzero(mask, as_tuple=False).view(-1).numpy()
    x_base = data.x.numpy()[idx]
    x_full = np.hstack([x_base, spatial_aggs[idx]]).astype(np.float32)
    curr_log = data.current_log_price.numpy()[idx].astype(np.float64)
    y_log = data.y.numpy()[idx].astype(np.float64)
    y_gbp = data.y_price.numpy()[idx].astype(np.float64)
    return {
        "X": x_full,
        "X_base": x_base,
        "X_prev": data.x_prev.numpy()[idx].astype(np.float32),
        "has_prev": data.has_prev.numpy()[idx].astype(bool),
        "curr_log": curr_log,
        "y_log": y_log,
        "y_delta": y_log - curr_log,
        "y_gbp": y_gbp,
        "listing_id": data.listing_id.numpy()[idx].astype(np.int64),
        "conformal_cal_mask": data.conformal_cal_mask.numpy()[idx].astype(bool),
        "snapshot_date": str(data.snapshot_date),
    }


def _pack_prediction_df(
    bundle: dict[str, np.ndarray],
    split_role: str,
    pred_q50_log: np.ndarray,
    pred_q05_log: np.ndarray | None = None,
    pred_q95_log: np.ndarray | None = None,
) -> pd.DataFrame:
    q50_l = np.clip(np.asarray(pred_q50_log, dtype=np.float64), 0.0, 10.0)
    q50_g = np.expm1(q50_l)
    data_dict: dict[str, Any] = {
        "listing_id": bundle["listing_id"],
        "snapshot_date": bundle["snapshot_date"],
        "split_role": split_role,
        "conformal_cal_mask": bundle["conformal_cal_mask"],
        "y_true_gbp": bundle["y_gbp"],
        "y_true_log": bundle["y_log"],
        "pred_q50_log": q50_l,
        "pred_q50_gbp": q50_g,
    }
    if pred_q05_log is not None and pred_q95_log is not None:
        q05_l = np.clip(np.minimum(np.asarray(pred_q05_log, dtype=np.float64), q50_l), 0.0, 10.0)
        q95_l = np.clip(np.maximum(np.asarray(pred_q95_log, dtype=np.float64), q50_l), 0.0, 10.0)
        data_dict["pred_q05_log"] = q05_l
        data_dict["pred_q95_log"] = q95_l
        data_dict["pred_q05_gbp"] = np.expm1(q05_l)
        data_dict["pred_q95_gbp"] = np.expm1(q95_l)
    return pd.DataFrame(data_dict)


def _log_baseline_to_mlflow(
    name: str,
    params: dict[str, Any],
    val_df: pd.DataFrame,
    id_df: pd.DataFrame,
    zs_df: pd.DataFrame,
    train_sec: float,
    infer_sec: float,
    pred_dir: Path,
) -> dict[str, Any]:
    has_intervals = "pred_q05_gbp" in id_df.columns and "pred_q95_gbp" in id_df.columns

    def _eval(df: pd.DataFrame, prefix: str) -> dict[str, float]:
        return evaluate_predictions(
            df["y_true_gbp"].to_numpy(),
            df["pred_q50_gbp"].to_numpy(),
            df["pred_q05_gbp"].to_numpy() if has_intervals else None,
            df["pred_q95_gbp"].to_numpy() if has_intervals else None,
            prefix=prefix,
        )

    metrics: dict[str, float] = {}
    metrics.update(_eval(val_df, "val"))
    metrics.update(_eval(id_df, "test_in_domain"))
    metrics.update(_eval(zs_df, "test_zero_shot"))
    metrics["train_wall_clock_sec"] = round(train_sec, 3)
    metrics["infer_in_domain_sec"] = round(infer_sec, 4)
    metrics["infer_ms_per_1k_nodes"] = round(
        (infer_sec / max(len(id_df), 1)) * 1_000_000.0, 3
    )

    all_preds = pd.concat([val_df, id_df, zs_df], ignore_index=True)
    pred_path = write_parquet_df(all_preds, pred_dir / f"{name}.parquet")

    with mlflow.start_run(run_name=f"baseline_{name}") as run:
        mlflow.log_params({"model_family": "baseline", "baseline_name": name, **params})
        mlflow.log_metrics(metrics)
        run_id = run.info.run_id

    return {
        "model": name,
        "mlflow_run_id": run_id,
        "predictions_path": str(pred_path),
        "elapsed_sec": round(train_sec + infer_sec, 2),
        "metrics": metrics,
    }


class SequenceQuantileBaseline(nn.Module):
    """Pure temporal LSTM or GRU baseline (no graph message passing) with multi-quantile head."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.15,
        rnn_type: str = "gru",
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        rnn_cls = nn.LSTM if rnn_type.lower() == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = NonCrossingQuantileHead(hidden_dim, dropout=dropout)

    def forward(
        self,
        x_prev: torch.Tensor,
        has_prev: torch.Tensor,
        x_cur: torch.Tensor,
        curr_log: torch.Tensor,
    ) -> torch.Tensor:
        h_cur = self.proj(x_cur)
        h_prev = self.proj(x_prev) * has_prev.unsqueeze(-1).float()
        seq = torch.stack([h_prev, h_cur], dim=1)
        out, _ = self.rnn(seq)
        h_final = self.norm(h_cur + out[:, -1, :])
        return self.head(h_final, curr_log)


def _train_sequence_baseline(
    rnn_type: str,
    tr: dict[str, np.ndarray],
    va: dict[str, np.ndarray],
    te_id: dict[str, np.ndarray],
    te_zs: dict[str, np.ndarray],
    hidden_dim: int,
    dropout: float,
    lr: float,
    epochs: int,
    batch_size: int,
    device: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, float]:
    set_global_seed(seed)
    model = SequenceQuantileBaseline(
        in_dim=tr["X_base"].shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
        rnn_type=rnn_type,
    ).to(device)
    criterion = MultiQuantilePinballLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    ds_tr = TensorDataset(
        torch.from_numpy(tr["X_prev"]),
        torch.from_numpy(tr["has_prev"]),
        torch.from_numpy(tr["X_base"]),
        torch.from_numpy(tr["curr_log"].astype(np.float32)),
        torch.from_numpy(tr["y_log"].astype(np.float32)),
    )
    loader_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    @torch.no_grad()
    def _predict_bundle(b: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
        model.eval()
        t_inf = time.perf_counter()
        ds = TensorDataset(
            torch.from_numpy(b["X_prev"]),
            torch.from_numpy(b["has_prev"]),
            torch.from_numpy(b["X_base"]),
            torch.from_numpy(b["curr_log"].astype(np.float32)),
        )
        preds = []
        for xp, hp, xc, cl in DataLoader(ds, batch_size=2048, shuffle=False):
            out = model(xp.to(device), hp.to(device), xc.to(device), cl.to(device))
            preds.append(out.cpu().numpy())
        return np.vstack(preds), time.perf_counter() - t_inf

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        for xp, hp, xc, cl, yt in loader_tr:
            opt.zero_grad(set_to_none=True)
            out = model(xp.to(device), hp.to(device), xc.to(device), cl.to(device))
            loss = criterion(out, yt.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        va_preds, _ = _predict_bundle(va)
        va_loss = float(
            criterion(
                torch.from_numpy(va_preds).to(device),
                torch.from_numpy(va["y_log"].astype(np.float32)).to(device),
            ).item()
        )
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 6:
                break

    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)

    va_p, _ = _predict_bundle(va)
    id_p, infer_sec = _predict_bundle(te_id)
    zs_p, _ = _predict_bundle(te_zs)

    return (
        _pack_prediction_df(va, "val", va_p[:, 1], va_p[:, 0], va_p[:, 2]),
        _pack_prediction_df(te_id, "test_in_domain", id_p[:, 1], id_p[:, 0], id_p[:, 2]),
        _pack_prediction_df(te_zs, "test_zero_shot", zs_p[:, 1], zs_p[:, 0], zs_p[:, 2]),
        train_sec,
        infer_sec,
    )


def run_baselines(
    pipeline_config_path: str | Path,
    model_config_path: str | Path,
    smoke: bool = False,
    device_override: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Run the full Phase 4 Baseline Ladder on identical Gold Fold-0 splits."""
    pipeline_cfg = load_yaml(pipeline_config_path)
    model_cfg = load_yaml(model_config_path)
    seed = set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    gold_dir = Path(pipeline_cfg.get("paths", {}).get("gold_dir", "data/gold"))
    graphs_dir = gold_dir / "graphs"
    pred_dir = gold_dir / "predictions" / "baselines"
    pred_dir.mkdir(parents=True, exist_ok=True)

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

    train_graph = load_graph_with_history(
        graphs_dir, train_snap, scope="indomain", prev_snapshot_date=train_prev_snap, edge_mode="full"
    )
    test_id_graph = load_graph_with_history(
        graphs_dir, test_snap, scope="indomain", prev_snapshot_date=test_prev_snap, edge_mode="full"
    )
    test_zs_graph = load_graph_with_history(
        graphs_dir, test_snap, scope="zeroshot", prev_snapshot_date=test_prev_snap, edge_mode="full"
    )

    # Compute leak-free spatial neighbor aggregates per scope graph
    tr_aggs = compute_spatial_neighbor_aggregates(train_graph)
    id_aggs = compute_spatial_neighbor_aggregates(test_id_graph)
    zs_aggs = compute_spatial_neighbor_aggregates(test_zs_graph)

    tr = _extract_tabular_bundle(train_graph, train_graph.train_mask, tr_aggs)
    va = _extract_tabular_bundle(train_graph, train_graph.val_mask, tr_aggs)
    te_id = _extract_tabular_bundle(test_id_graph, test_id_graph.test_in_domain_mask, id_aggs)
    te_zs = _extract_tabular_bundle(test_zs_graph, test_zs_graph.test_zero_shot_mask, zs_aggs)

    if smoke:
        cap = min(4096, len(tr["y_log"]))
        for k in ("X", "X_base", "X_prev", "has_prev", "curr_log", "y_log", "y_delta", "y_gbp", "listing_id", "conformal_cal_mask"):
            tr[k] = tr[k][:cap]

    base_cfg = model_cfg.get("baselines", {})
    gnn_cfg = model_cfg.get("dyncomp_gnn", {})
    device = resolve_torch_device(device_override or "auto")
    configure_mlflow(pipeline_cfg)

    print(
        f"=== Phase 4A: Running Baseline Ladder (train={len(tr['y_log']):,}, "
        f"val={len(va['y_log']):,}, test_in_domain={len(te_id['y_log']):,}, "
        f"test_zero_shot={len(te_zs['y_log']):,}, smoke={smoke}) ==="
    )

    results: dict[str, dict[str, Any]] = {}

    # 1. Naive: Last-Observed Price
    t0 = time.perf_counter()
    results["naive_last_price"] = _log_baseline_to_mlflow(
        name="naive_last_price",
        params={"smoke": smoke},
        val_df=_pack_prediction_df(va, "val", va["curr_log"]),
        id_df=_pack_prediction_df(te_id, "test_in_domain", te_id["curr_log"]),
        zs_df=_pack_prediction_df(te_zs, "test_zero_shot", te_zs["curr_log"]),
        train_sec=0.0,
        infer_sec=time.perf_counter() - t0,
        pred_dir=pred_dir,
    )

    # 2. Naive: Rolling / Market-Anchor Mean (0.5 * current_log_price + 0.5 * as-of-t borough_type median)
    # Retrieve unscaled asof_borough_type_log_price_median from train scaler + scaled feature col 1
    with (gold_dir / "feature_scaler.json").open("r", encoding="utf-8") as fh:
        scaler_meta = json.load(fh)
    anchor_mu = scaler_meta["means"]["asof_borough_type_log_price_median"]
    anchor_sd = scaler_meta["stds"]["asof_borough_type_log_price_median"]

    def _rolling_anchor_pred(b: dict[str, np.ndarray]) -> np.ndarray:
        anchor_log = b["X_base"][:, 1] * anchor_sd + anchor_mu
        return 0.7 * b["curr_log"] + 0.3 * anchor_log

    t0 = time.perf_counter()
    results["naive_rolling_mean"] = _log_baseline_to_mlflow(
        name="naive_rolling_mean",
        params={"weight_curr": 0.7, "weight_asof_anchor": 0.3, "smoke": smoke},
        val_df=_pack_prediction_df(va, "val", _rolling_anchor_pred(va)),
        id_df=_pack_prediction_df(te_id, "test_in_domain", _rolling_anchor_pred(te_id)),
        zs_df=_pack_prediction_df(te_zs, "test_zero_shot", _rolling_anchor_pred(te_zs)),
        train_sec=0.0,
        infer_sec=time.perf_counter() - t0,
        pred_dir=pred_dir,
    )

    # 3. Linear: Ridge & LASSO (predicting log-price residual delta)
    for lin_name, lin_model, alpha_val in [
        ("ridge", Ridge(alpha=float(base_cfg.get("ridge_alpha", 1.0)), random_state=seed), float(base_cfg.get("ridge_alpha", 1.0))),
        ("lasso", Lasso(alpha=float(base_cfg.get("lasso_alpha", 0.01)), random_state=seed, max_iter=2000), float(base_cfg.get("lasso_alpha", 0.01))),
    ]:
        t0 = time.perf_counter()
        lin_model.fit(tr["X"], tr["y_delta"])
        t_tr = time.perf_counter() - t0
        t_inf0 = time.perf_counter()
        p_id = te_id["curr_log"] + lin_model.predict(te_id["X"])
        t_inf = time.perf_counter() - t_inf0
        p_va = va["curr_log"] + lin_model.predict(va["X"])
        p_zs = te_zs["curr_log"] + lin_model.predict(te_zs["X"])
        results[lin_name] = _log_baseline_to_mlflow(
            name=lin_name,
            params={"alpha": alpha_val, "num_features": int(tr["X"].shape[1]), "smoke": smoke},
            val_df=_pack_prediction_df(va, "val", p_va),
            id_df=_pack_prediction_df(te_id, "test_in_domain", p_id),
            zs_df=_pack_prediction_df(te_zs, "test_zero_shot", p_zs),
            train_sec=t_tr,
            infer_sec=t_inf,
            pred_dir=pred_dir,
        )

    # 4. Tabular: LightGBM with spatial neighbor features (q05, q50, q95 multi-quantile)
    lgb_cfg = base_cfg.get("lightgbm", {})
    n_est_lgb = 60 if smoke else int(lgb_cfg.get("n_estimators", 500))
    t0 = time.perf_counter()
    lgb_models = {}
    for q_name, q_alpha in [("q05", 0.05), ("q50", 0.50), ("q95", 0.95)]:
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q_alpha,
            n_estimators=n_est_lgb,
            learning_rate=float(lgb_cfg.get("learning_rate", 0.05)),
            num_leaves=int(lgb_cfg.get("num_leaves", 63)),
            subsample=float(lgb_cfg.get("subsample", 0.8)),
            colsample_bytree=float(lgb_cfg.get("colsample_bytree", 0.8)),
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        m.fit(
            tr["X"],
            tr["y_delta"],
            eval_set=[(va["X"], va["y_delta"])],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        lgb_models[q_name] = m
    t_tr = time.perf_counter() - t0
    t_inf0 = time.perf_counter()
    id_q05 = te_id["curr_log"] + lgb_models["q05"].predict(te_id["X"])
    id_q50 = te_id["curr_log"] + lgb_models["q50"].predict(te_id["X"])
    id_q95 = te_id["curr_log"] + lgb_models["q95"].predict(te_id["X"])
    t_inf = time.perf_counter() - t_inf0

    va_q05 = va["curr_log"] + lgb_models["q05"].predict(va["X"])
    va_q50 = va["curr_log"] + lgb_models["q50"].predict(va["X"])
    va_q95 = va["curr_log"] + lgb_models["q95"].predict(va["X"])

    zs_q05 = te_zs["curr_log"] + lgb_models["q05"].predict(te_zs["X"])
    zs_q50 = te_zs["curr_log"] + lgb_models["q50"].predict(te_zs["X"])
    zs_q95 = te_zs["curr_log"] + lgb_models["q95"].predict(te_zs["X"])

    results["lightgbm_spatial"] = _log_baseline_to_mlflow(
        name="lightgbm_spatial",
        params={"n_estimators": n_est_lgb, "num_features": int(tr["X"].shape[1]), "smoke": smoke},
        val_df=_pack_prediction_df(va, "val", va_q50, va_q05, va_q95),
        id_df=_pack_prediction_df(te_id, "test_in_domain", id_q50, id_q05, id_q95),
        zs_df=_pack_prediction_df(te_zs, "test_zero_shot", zs_q50, zs_q05, zs_q95),
        train_sec=t_tr,
        infer_sec=t_inf,
        pred_dir=pred_dir,
    )

    # 5. Tabular: XGBoost with spatial neighbor features (L1 absolute error objective)
    xgb_cfg = base_cfg.get("xgboost", {})
    n_est_xgb = 60 if smoke else int(xgb_cfg.get("n_estimators", 500))
    t0 = time.perf_counter()
    xgb_model = xgb.XGBRegressor(
        objective="reg:absoluteerror",
        n_estimators=n_est_xgb,
        learning_rate=float(xgb_cfg.get("learning_rate", 0.05)),
        max_depth=int(xgb_cfg.get("max_depth", 6)),
        subsample=float(xgb_cfg.get("subsample", 0.8)),
        colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
        early_stopping_rounds=30,
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
    )
    xgb_model.fit(tr["X"], tr["y_delta"], eval_set=[(va["X"], va["y_delta"])], verbose=False)
    t_tr = time.perf_counter() - t0
    t_inf0 = time.perf_counter()
    p_id = te_id["curr_log"] + xgb_model.predict(te_id["X"])
    t_inf = time.perf_counter() - t_inf0
    p_va = va["curr_log"] + xgb_model.predict(va["X"])
    p_zs = te_zs["curr_log"] + xgb_model.predict(te_zs["X"])

    results["xgboost_spatial"] = _log_baseline_to_mlflow(
        name="xgboost_spatial",
        params={"n_estimators": n_est_xgb, "num_features": int(tr["X"].shape[1]), "smoke": smoke},
        val_df=_pack_prediction_df(va, "val", p_va),
        id_df=_pack_prediction_df(te_id, "test_in_domain", p_id),
        zs_df=_pack_prediction_df(te_zs, "test_zero_shot", p_zs),
        train_sec=t_tr,
        infer_sec=t_inf,
        pred_dir=pred_dir,
    )

    # 6. Neural Sequence (No Graph): LSTM & GRU
    rnn_epochs = 3 if smoke else 25
    for rnn_type in ("lstm", "gru"):
        va_df, id_df, zs_df, t_tr, t_inf = _train_sequence_baseline(
            rnn_type=rnn_type,
            tr=tr,
            va=va,
            te_id=te_id,
            te_zs=te_zs,
            hidden_dim=int(gnn_cfg.get("gru_hidden_dim", 64)),
            dropout=float(gnn_cfg.get("dropout", 0.15)),
            lr=float(gnn_cfg.get("training", {}).get("lr", 0.001)),
            epochs=rnn_epochs,
            batch_size=1024,
            device=device,
            seed=seed,
        )
        results[rnn_type] = _log_baseline_to_mlflow(
            name=rnn_type,
            params={"epochs": rnn_epochs, "hidden_dim": int(gnn_cfg.get("gru_hidden_dim", 64)), "device": device, "smoke": smoke},
            val_df=va_df,
            id_df=id_df,
            zs_df=zs_df,
            train_sec=t_tr,
            infer_sec=t_inf,
            pred_dir=pred_dir,
        )

    # 7. Static Graph Baseline: Static GATv2 (static geographic proximity only, no RDSS, no GRU)
    static_res = train_and_evaluate_dyncomp_gnn(
        pipeline_config_path=pipeline_config_path,
        model_config_path=model_config_path,
        encoder_type="gatv2",
        edge_mode="static_geo",
        use_gru=False,
        run_name="baseline_static_gatv2",
        epochs_override=3 if smoke else 25,
        device_override=device_override,
        smoke=smoke,
    )
    results["static_gatv2"] = static_res

    summary_path = pred_dir / "baselines_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("\n=== Phase 4A Baseline Ladder Comparison ===")
    print(metrics_summary_table(results))
    print(f"Saved baseline summaries to {summary_path}")
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 4A: Train & Evaluate Baseline Ladder")
    parser.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run on sample slice.")
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_baselines(
        pipeline_config_path=args.pipeline_config,
        model_config_path=args.model_config,
        smoke=args.smoke,
        device_override=args.device,
    )


if __name__ == "__main__":
    main()
