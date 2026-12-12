"""Phase 3C: Gold Layer — Sparse Haversine BallTree DCA Graphs (PyTorch Geometric).

Builds per-snapshot Dynamic Competitive Affinity (DCA) sparse graphs without ever
forming dense N x N matrices:
    w_ij^(t) = exp(-d_ij^2 / (2 * sigma_d^2)) * psi(x_i, x_j) * exp(-gamma * |s_i^(t) - s_j^(t)|)

Directed edges follow PyTorch Geometric message-passing convention j -> i (neighbor j
sending competitive signal to listing i), with both symmetric affinity components and
asymmetric signed competitive gaps (s_j - s_i, log_price_j - log_price_i, rating_j - rating_i).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import BallTree
from torch_geometric.data import Data

from src.utils.io import load_yaml, read_parquet_df, set_global_seed
from src.utils.leakage import assert_graph_integrity_and_isolation

EARTH_RADIUS_KM = 6371.0088

EDGE_FEATURE_NAMES_ASYM = [
    "w_dca",
    "geo_kernel",
    "psi_struct",
    "sent_affinity",
    "signed_sentiment_gap",
    "signed_log_price_gap",
    "signed_rating_gap",
]

EDGE_FEATURE_NAMES_SYM = [
    "w_dca",
    "geo_kernel",
    "psi_struct",
    "sent_affinity",
]


def compute_dca_edges_balltree(
    lat: np.ndarray,
    lon: np.ndarray,
    room_type: np.ndarray,
    accommodates: np.ndarray,
    rdss_score: np.ndarray,
    log_price_gbp: np.ndarray,
    review_rating: np.ndarray,
    k_neighbors: int = 15,
    max_radius_km: float | None = 5.0,
    sigma_d_km: float = 1.5,
    gamma: float = 1.0,
    same_room_type_weight: float = 1.0,
    diff_room_type_weight: float = 0.25,
    capacity_sigma: float = 2.0,
    include_asymmetric_edges: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Build sparse directed DCA edges [2, E] (j -> i) and edge_attr [E, D] via BallTree."""
    n = len(lat)
    edge_names = EDGE_FEATURE_NAMES_ASYM if include_asymmetric_edges else EDGE_FEATURE_NAMES_SYM
    if n <= 1:
        return (
            np.zeros((2, 0), dtype=np.int64),
            np.zeros((0, len(edge_names)), dtype=np.float32),
            {"mean_degree": 0.0, "mean_distance_km": 0.0, "mean_w_dca": 0.0},
        )

    coords_rad = np.radians(np.column_stack([lat.astype(np.float64), lon.astype(np.float64)]))
    tree = BallTree(coords_rad, metric="haversine")

    k_eff = min(int(k_neighbors) + 1, n)
    dist_rad, nbr_idx = tree.query(coords_rad, k=k_eff)
    dist_km = dist_rad * EARTH_RADIUS_KM

    # Build directed edges j -> i (source = neighbor j, target = listing i)
    dst_grid = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], nbr_idx.shape)
    src_grid = nbr_idx.astype(np.int64)

    # Remove self-loops; also enforce optional max_radius_km while keeping at least the nearest
    # non-self neighbor so rural outer-London listings never become zero-degree orphans.
    not_self = src_grid != dst_grid

    if max_radius_km is not None:
        within_radius = dist_km <= float(max_radius_km)
        # Find the first non-self column per row to guarantee at least 1 neighbor
        first_non_self = np.zeros_like(not_self)
        first_col = np.argmax(not_self, axis=1)
        first_non_self[np.arange(n), first_col] = not_self[np.arange(n), first_col]
        keep_mask = not_self & (within_radius | first_non_self)
    else:
        keep_mask = not_self

    # Cap at k_neighbors per target node in case self wasn't in the returned top k+1 (co-located ties)
    cum_per_row = np.cumsum(keep_mask, axis=1)
    keep_mask = keep_mask & (cum_per_row <= int(k_neighbors))

    src = src_grid[keep_mask]
    dst = dst_grid[keep_mask]
    d_ij = dist_km[keep_mask].astype(np.float64)

    # 1. Geographic proximity kernel: exp(-d_ij^2 / (2 * sigma_d^2))
    geo_kernel = np.exp(-(d_ij ** 2) / (2.0 * (float(sigma_d_km) ** 2)))

    # 2. Structural substitutability psi(x_i, x_j): room_type * capacity Gaussian
    same_room = room_type[src] == room_type[dst]
    psi_room = np.where(same_room, float(same_room_type_weight), float(diff_room_type_weight))
    cap_diff = accommodates[src].astype(np.float64) - accommodates[dst].astype(np.float64)
    psi_cap = np.exp(-(cap_diff ** 2) / (2.0 * (float(capacity_sigma) ** 2)))
    psi_struct = psi_room * psi_cap

    # 3. Sentiment affinity: exp(-gamma * |s_i^(t) - s_j^(t)|)
    s_src = rdss_score[src].astype(np.float64)
    s_dst = rdss_score[dst].astype(np.float64)
    sent_affinity = np.exp(-float(gamma) * np.abs(s_dst - s_src))

    # 4. Full Dynamic Competitive Affinity weight
    w_dca = geo_kernel * psi_struct * sent_affinity

    if include_asymmetric_edges:
        # Directed j -> i signed gaps: positive means competitor j is higher than target i
        signed_sentiment_gap = s_src - s_dst
        signed_log_price_gap = (
            log_price_gbp[src].astype(np.float64) - log_price_gbp[dst].astype(np.float64)
        )
        signed_rating_gap = (
            review_rating[src].astype(np.float64) - review_rating[dst].astype(np.float64)
        )
        edge_attr = np.column_stack(
            [
                w_dca,
                geo_kernel,
                psi_struct,
                sent_affinity,
                signed_sentiment_gap,
                signed_log_price_gap,
                signed_rating_gap,
            ]
        ).astype(np.float32)
    else:
        edge_attr = np.column_stack(
            [w_dca, geo_kernel, psi_struct, sent_affinity]
        ).astype(np.float32)

    edge_index = np.vstack([src, dst]).astype(np.int64)
    stats = {
        "mean_degree": round(float(edge_index.shape[1] / n), 3),
        "mean_distance_km": round(float(d_ij.mean()), 4) if len(d_ij) > 0 else 0.0,
        "median_distance_km": round(float(np.median(d_ij)), 4) if len(d_ij) > 0 else 0.0,
        "mean_w_dca": round(float(w_dca.mean()), 6) if len(w_dca) > 0 else 0.0,
        "std_w_dca": round(float(w_dca.std()), 6) if len(w_dca) > 0 else 0.0,
    }
    return edge_index, edge_attr, stats


def build_pyg_snapshot_graph(
    snap_df: pd.DataFrame,
    scaled_feature_cols: list[str],
    raw_feature_cols: list[str],
    dca_cfg: dict[str, Any],
    snapshot_date: str,
    graph_scope: str,
    holdout_boroughs: list[str],
    split_roles_map: dict[int, str] | None = None,
    conformal_cal_ids: set[int] | None = None,
) -> tuple[Data, dict[str, Any]]:
    """Build and validate a PyTorch Geometric Data object for one snapshot scope."""
    df = snap_df.reset_index(drop=True)
    n = len(df)
    include_asym = bool(dca_cfg.get("include_asymmetric_edges", True))
    edge_feature_names = (
        list(EDGE_FEATURE_NAMES_ASYM) if include_asym else list(EDGE_FEATURE_NAMES_SYM)
    )

    edge_index_np, edge_attr_np, edge_stats = compute_dca_edges_balltree(
        lat=df["latitude"].to_numpy(),
        lon=df["longitude"].to_numpy(),
        room_type=df["room_type"].astype(str).to_numpy(),
        accommodates=df["accommodates"].to_numpy(),
        rdss_score=df["rdss_score"].to_numpy(),
        log_price_gbp=df["log_price_gbp"].to_numpy(),
        review_rating=df["review_scores_rating"].to_numpy(),
        k_neighbors=int(dca_cfg.get("k_neighbors", 15)),
        max_radius_km=dca_cfg.get("max_radius_km", 5.0),
        sigma_d_km=float(dca_cfg.get("sigma_d_km", 1.5)),
        gamma=float(dca_cfg.get("gamma", 1.0)),
        same_room_type_weight=float(dca_cfg.get("same_room_type_weight", 1.0)),
        diff_room_type_weight=float(dca_cfg.get("diff_room_type_weight", 0.25)),
        capacity_sigma=float(dca_cfg.get("capacity_sigma", 2.0)),
        include_asymmetric_edges=include_asym,
    )

    assert_graph_integrity_and_isolation(
        edge_index=edge_index_np,
        edge_attr=edge_attr_np,
        num_nodes=n,
        node_boroughs=df["neighbourhood_cleansed"].astype(str).tolist(),
        holdout_boroughs=holdout_boroughs,
        require_no_holdout_nodes=(graph_scope == "indomain"),
    )

    x = torch.from_numpy(df[scaled_feature_cols].to_numpy(dtype=np.float32, copy=True))
    y = torch.from_numpy(df["target_log_price_gbp"].to_numpy(dtype=np.float32, copy=True))
    y_price = torch.from_numpy(df["target_price_gbp"].to_numpy(dtype=np.float32, copy=True))
    current_log_price = torch.from_numpy(df["log_price_gbp"].to_numpy(dtype=np.float32, copy=True))
    y_mask = torch.from_numpy(df["has_target"].to_numpy(dtype=bool, copy=True))
    listing_ids = df["listing_id"].to_numpy(dtype=np.int64, copy=True)

    roles_map = split_roles_map or {}
    cal_set = conformal_cal_ids or set()
    roles = np.array([roles_map.get(int(lid), "unassigned") for lid in listing_ids])
    holdout_set = set(holdout_boroughs)
    holdout_mask = df["neighbourhood_cleansed"].isin(holdout_set).to_numpy(dtype=bool)

    data = Data(
        x=x,
        edge_index=torch.from_numpy(edge_index_np),
        edge_attr=torch.from_numpy(edge_attr_np),
        y=y,
        y_price=y_price,
        current_log_price=current_log_price,
        y_mask=y_mask,
        listing_id=torch.from_numpy(listing_ids),
        train_mask=torch.from_numpy(roles == "train"),
        val_mask=torch.from_numpy(roles == "val"),
        test_in_domain_mask=torch.from_numpy(roles == "test_in_domain"),
        test_zero_shot_mask=torch.from_numpy(roles == "test_zero_shot"),
        conformal_cal_mask=torch.from_numpy(
            np.array([int(lid) in cal_set for lid in listing_ids], dtype=bool)
        ),
        holdout_borough_mask=torch.from_numpy(holdout_mask),
    )
    data.snapshot_date = snapshot_date
    data.graph_scope = graph_scope
    data.feature_names = list(raw_feature_cols)
    data.edge_feature_names = edge_feature_names

    meta = {
        "snapshot_date": snapshot_date,
        "graph_scope": graph_scope,
        "num_nodes": int(n),
        "num_edges": int(edge_index_np.shape[1]),
        "num_node_features": int(x.shape[1]),
        "num_edge_features": int(edge_attr_np.shape[1]),
        "labeled_nodes": int(y_mask.sum().item()),
        "train_nodes": int(data.train_mask.sum().item()),
        "val_nodes": int(data.val_mask.sum().item()),
        "test_in_domain_nodes": int(data.test_in_domain_mask.sum().item()),
        "test_zero_shot_nodes": int(data.test_zero_shot_mask.sum().item()),
        **edge_stats,
    }
    return data, meta


class PureTorchNeighborLoader:
    """Memory-safe pure-PyTorch k-hop mini-batch neighbor loader (PyG NeighborLoader compatible).

    Guarantees seed target nodes occupy indices [0 .. batch_size - 1] in each yielded
    torch_geometric.data.Data mini-batch, matching PyG's NeighborLoader contract without
    requiring external pyg-lib or torch-sparse C++ extensions.
    """

    def __init__(
        self,
        data: Data,
        num_neighbors: list[int],
        input_nodes: torch.Tensor,
        batch_size: int = 1024,
        shuffle: bool = False,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.num_neighbors = [int(k) for k in num_neighbors]
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

        if input_nodes.dtype == torch.bool:
            self.seed_nodes = torch.nonzero(input_nodes, as_tuple=False).view(-1).numpy()
        else:
            self.seed_nodes = input_nodes.view(-1).numpy().astype(np.int64)

        # Pre-sort incoming edges by destination node (CSC-like pointer arrays) in O(E log E)
        num_nodes = int(data.num_nodes)
        edge_index = data.edge_index.numpy()
        src = edge_index[0]
        dst = edge_index[1]
        order = np.argsort(dst, kind="mergesort")
        self._sorted_src = src[order]
        self._sorted_edge_ids = order
        counts = np.bincount(dst, minlength=num_nodes)
        self._colptr = np.zeros(num_nodes + 1, dtype=np.int64)
        np.cumsum(counts, out=self._colptr[1:])
        self._num_nodes = num_nodes

    def __len__(self) -> int:
        if len(self.seed_nodes) == 0:
            return 0
        return (len(self.seed_nodes) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1
        seeds = self.seed_nodes.copy()
        if self.shuffle:
            rng.shuffle(seeds)

        for start in range(0, len(seeds), self.batch_size):
            batch_seeds = seeds[start : start + self.batch_size]
            yield self._sample_subgraph(batch_seeds, rng)

    def _sample_subgraph(self, batch_seeds: np.ndarray, rng: np.random.Generator) -> Data:
        # Maintain ordered node list with seed nodes strictly at [0 .. len(batch_seeds) - 1]
        node_to_local: dict[int, int] = {int(n): idx for idx, n in enumerate(batch_seeds)}
        ordered_nodes: list[int] = [int(n) for n in batch_seeds]
        frontier: list[int] = list(ordered_nodes)

        sampled_src_local: list[int] = []
        sampled_dst_local: list[int] = []
        sampled_edge_ids: list[int] = []

        colptr = self._colptr
        sorted_src = self._sorted_src
        sorted_eids = self._sorted_edge_ids

        for fanout in self.num_neighbors:
            next_frontier: list[int] = []
            for dst_global in frontier:
                lo = int(colptr[dst_global])
                hi = int(colptr[dst_global + 1])
                deg = hi - lo
                if deg == 0:
                    continue

                if fanout > 0 and deg > fanout:
                    if self.shuffle:
                        chosen = lo + rng.choice(deg, size=fanout, replace=False)
                    else:
                        chosen = np.arange(lo, lo + fanout, dtype=np.int64)
                else:
                    chosen = np.arange(lo, hi, dtype=np.int64)

                dst_local = node_to_local[dst_global]
                for pos in chosen:
                    src_global = int(sorted_src[pos])
                    src_local = node_to_local.get(src_global)
                    if src_local is None:
                        src_local = len(ordered_nodes)
                        node_to_local[src_global] = src_local
                        ordered_nodes.append(src_global)
                        next_frontier.append(src_global)
                    sampled_src_local.append(src_local)
                    sampled_dst_local.append(dst_local)
                    sampled_edge_ids.append(int(sorted_eids[pos]))
            frontier = next_frontier

        n_id = torch.tensor(ordered_nodes, dtype=torch.long)
        if sampled_edge_ids:
            e_id = torch.tensor(sampled_edge_ids, dtype=torch.long)
            sub_edge_index = torch.tensor(
                [sampled_src_local, sampled_dst_local], dtype=torch.long
            )
            sub_edge_attr = self.data.edge_attr[e_id]
        else:
            sub_edge_index = torch.zeros((2, 0), dtype=torch.long)
            sub_edge_attr = torch.zeros((0, self.data.edge_attr.shape[1]), dtype=torch.float32)

        sub = Data(
            x=self.data.x[n_id],
            edge_index=sub_edge_index,
            edge_attr=sub_edge_attr,
            y=self.data.y[n_id],
            y_price=self.data.y_price[n_id],
            current_log_price=self.data.current_log_price[n_id],
            y_mask=self.data.y_mask[n_id],
            listing_id=self.data.listing_id[n_id],
            n_id=n_id,
        )
        sub.batch_size = int(len(batch_seeds))
        return sub


def make_neighbor_loader(
    data: Data,
    num_neighbors: list[int],
    input_nodes: torch.Tensor,
    batch_size: int = 1024,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
):
    """Return PyG NeighborLoader if pyg-lib/torch-sparse is available, else PureTorchNeighborLoader."""
    import torch_geometric.typing

    if torch_geometric.typing.WITH_PYG_LIB or torch_geometric.typing.WITH_TORCH_SPARSE:
        from torch_geometric.loader import NeighborLoader

        return NeighborLoader(
            data,
            num_neighbors=num_neighbors,
            input_nodes=input_nodes,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )
    return PureTorchNeighborLoader(
        data=data,
        num_neighbors=num_neighbors,
        input_nodes=input_nodes,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )


def run_gold_dca_graphs(
    pipeline_config_path: str | Path,
    model_config_path: str | Path,
) -> dict[str, Any]:
    """Build and serialize sparse PyG DCA graphs per snapshot across scopes."""
    t0 = time.perf_counter()
    pipeline_cfg = load_yaml(pipeline_config_path)
    model_cfg = load_yaml(model_config_path)
    set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    gold_dir = Path(pipeline_cfg.get("paths", {}).get("gold_dir", "data/gold"))
    graphs_dir = gold_dir / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    holdout_boroughs = pipeline_cfg.get("splits", {}).get("zero_shot_holdout_boroughs", [])
    holdout_set = set(holdout_boroughs)
    dca_cfg = model_cfg.get("dca_graph", {})

    features_df = read_parquet_df(gold_dir / "features.parquet")
    splits_df = read_parquet_df(gold_dir / "split_assignments.parquet")
    with (gold_dir / "feature_columns.json").open("r", encoding="utf-8") as fh:
        feat_meta = json.load(fh)
    raw_feature_cols = feat_meta["raw_feature_columns"]
    scaled_feature_cols = feat_meta["scaled_feature_columns"]

    features_df["snapshot_date_str"] = pd.to_datetime(features_df["snapshot_date"]).dt.strftime(
        "%Y-%m-%d"
    )
    fold0 = splits_df[splits_df["fold_id"] == 0].copy()
    fold0["snapshot_date_str"] = pd.to_datetime(fold0["snapshot_date"]).dt.strftime("%Y-%m-%d")

    snapshot_dates = sorted(features_df["snapshot_date_str"].unique().tolist())
    print(
        f"=== Phase 3C: Gold Sparse DCA PyG Graph Construction ({len(snapshot_dates)} snapshots) ==="
    )

    graph_manifest_entries: list[dict[str, Any]] = []

    for snap_date in snapshot_dates:
        snap_df = features_df[features_df["snapshot_date_str"] == snap_date].copy()
        fold_snap = fold0[fold0["snapshot_date_str"] == snap_date]
        roles_map = dict(
            zip(fold_snap["listing_id"].astype(int), fold_snap["split_role"].astype(str))
        )
        cal_ids = set(
            fold_snap.loc[fold_snap["is_conformal_cal"], "listing_id"].astype(int).tolist()
        )

        scopes = {
            "indomain": snap_df[~snap_df["neighbourhood_cleansed"].isin(holdout_set)],
            "zeroshot": snap_df[snap_df["neighbourhood_cleansed"].isin(holdout_set)],
            "full": snap_df,
        }

        for scope_name, scope_df in scopes.items():
            if len(scope_df) == 0:
                continue
            t_g = time.perf_counter()
            data_obj, meta = build_pyg_snapshot_graph(
                snap_df=scope_df,
                scaled_feature_cols=scaled_feature_cols,
                raw_feature_cols=raw_feature_cols,
                dca_cfg=dca_cfg,
                snapshot_date=snap_date,
                graph_scope=scope_name,
                holdout_boroughs=holdout_boroughs,
                split_roles_map=roles_map,
                conformal_cal_ids=cal_ids,
            )
            out_pt = graphs_dir / f"graph_{snap_date}_{scope_name}.pt"
            torch.save(data_obj, out_pt)
            meta["file_path"] = str(out_pt)
            meta["file_size_mb"] = round(out_pt.stat().st_size / (1024 * 1024), 2)
            meta["elapsed_sec"] = round(time.perf_counter() - t_g, 2)
            graph_manifest_entries.append(meta)

            print(
                f"  - {snap_date} [{scope_name:<8}]: "
                f"{meta['num_nodes']:>6,} nodes | {meta['num_edges']:>8,} edges "
                f"(deg={meta['mean_degree']:.1f}, med_d={meta['median_distance_km']:.2f}km, "
                f"mean_w={meta['mean_w_dca']:.3f}) | "
                f"{meta['file_size_mb']:.1f} MB ({meta['elapsed_sec']:.1f}s)"
            )

    manifest = {
        "layer": "gold_dca_graphs",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "dca_hyperparams": dca_cfg,
        "edge_feature_names": (
            list(EDGE_FEATURE_NAMES_ASYM)
            if dca_cfg.get("include_asymmetric_edges", True)
            else list(EDGE_FEATURE_NAMES_SYM)
        ),
        "graphs": graph_manifest_entries,
    }
    manifest_path = graphs_dir / "graph_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print(
        f"Saved {len(graph_manifest_entries)} sparse PyG graph objects and {manifest_path} "
        f"in {manifest['elapsed_sec']:.1f}s."
    )
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 3C: Gold Sparse DCA PyG Graph Builder")
    parser.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_gold_dca_graphs(
        pipeline_config_path=args.pipeline_config,
        model_config_path=args.model_config,
    )


if __name__ == "__main__":
    main()
