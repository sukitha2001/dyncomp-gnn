"""Automated anti-leakage assertion utilities for DynComp-GNN.

Every feature, sentiment state, prior, scaler fit, and graph edge at snapshot t
must strictly use information with timestamps <= t, while targets live strictly at
t + delta. Zero-shot hold-out boroughs must never appear in training or validation.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd


class LeakageError(AssertionError):
    """Raised whenever a temporal, target, or spatial hold-out leakage invariant fails."""


FORBIDDEN_FEATURE_PREFIXES = ("target_", "y_", "next_", "future_")
FORBIDDEN_FEATURE_NAMES = {"target", "y", "label", "target_price_gbp", "target_log_price_gbp"}


def assert_temporal_target_ordering(
    df: pd.DataFrame,
    feature_date_col: str = "snapshot_date",
    target_date_col: str = "target_snapshot_date",
) -> None:
    """Assert that every labeled row has target_snapshot_date strictly > snapshot_date."""
    if target_date_col not in df.columns:
        raise LeakageError(f"Missing target date column '{target_date_col}'.")
    labeled = df[df[target_date_col].notna()]
    if len(labeled) == 0:
        return
    feat_ts = pd.to_datetime(labeled[feature_date_col])
    targ_ts = pd.to_datetime(labeled[target_date_col])
    bad_mask = targ_ts <= feat_ts
    if bad_mask.any():
        n_bad = int(bad_mask.sum())
        raise LeakageError(
            f"Temporal target leakage detected: {n_bad} row(s) have "
            f"{target_date_col} <= {feature_date_col}."
        )


def assert_no_future_timestamps(
    df: pd.DataFrame,
    asof_col: str = "snapshot_date",
    timestamp_cols: Sequence[str] = ("last_review", "first_review", "host_since"),
) -> None:
    """Assert that non-null event timestamp columns never exceed the as-of snapshot_date."""
    asof_ts = pd.to_datetime(df[asof_col])
    for col in timestamp_cols:
        if col not in df.columns:
            continue
        col_ts = pd.to_datetime(df[col], errors="coerce")
        valid = col_ts.notna()
        bad = valid & (col_ts > asof_ts)
        if bad.any():
            n_bad = int(bad.sum())
            max_diff = int((col_ts[bad] - asof_ts[bad]).dt.days.max())
            raise LeakageError(
                f"Future timestamp leakage in '{col}': {n_bad} row(s) exceed {asof_col} "
                f"(max +{max_diff} days)."
            )


def assert_no_target_columns_in_features(feature_cols: Iterable[str]) -> None:
    """Assert no target or future-looking column names appear in model feature lists."""
    bad = [
        c
        for c in feature_cols
        if c in FORBIDDEN_FEATURE_NAMES or c.lower().startswith(FORBIDDEN_FEATURE_PREFIXES)
    ]
    if bad:
        raise LeakageError(f"Target/future columns found in feature list: {bad}")


def assert_zero_shot_spatial_isolation(
    splits_df: pd.DataFrame,
    holdout_boroughs: Sequence[str],
    borough_col: str = "neighbourhood_cleansed",
    role_col: str = "split_role",
) -> None:
    """Assert zero-shot hold-out boroughs NEVER appear in train or val splits."""
    holdout_set = set(holdout_boroughs)
    if not holdout_set:
        return
    in_holdout = splits_df[borough_col].isin(holdout_set)
    bad_roles = splits_df[role_col].isin(["train", "val", "train_cal"])
    leaked = splits_df[in_holdout & bad_roles]
    if len(leaked) > 0:
        leaked_boroughs = sorted(leaked[borough_col].unique().tolist())
        raise LeakageError(
            f"Spatial hold-out leakage: {len(leaked)} row(s) from hold-out boroughs "
            f"{leaked_boroughs} appeared in train/val splits!"
        )

    # Also ensure non-holdout boroughs are never mislabeled as test_zero_shot
    misplaced = splits_df[(~in_holdout) & (splits_df[role_col] == "test_zero_shot")]
    if len(misplaced) > 0:
        raise LeakageError(
            f"{len(misplaced)} non-holdout row(s) were mislabeled as 'test_zero_shot'."
        )


def assert_rolling_origin_order(splits_df: pd.DataFrame) -> None:
    """Assert rolling-origin temporal separation: max(train target date) <= min(test feature date)."""
    if "fold_id" not in splits_df.columns:
        folds = [("default", splits_df)]
    else:
        folds = list(splits_df.groupby("fold_id"))

    for fold_id, sub in folds:
        train_rows = sub[sub["split_role"].isin(["train", "val"])]
        test_rows = sub[sub["split_role"].isin(["test_in_domain", "test_zero_shot"])]
        if len(train_rows) == 0 or len(test_rows) == 0:
            continue

        max_train_feat = pd.to_datetime(train_rows["snapshot_date"]).max()
        max_train_target = pd.to_datetime(train_rows["target_snapshot_date"]).max()
        min_test_feat = pd.to_datetime(test_rows["snapshot_date"]).min()

        if max_train_feat >= min_test_feat:
            raise LeakageError(
                f"[Fold {fold_id}] Temporal overlap: max train snapshot ({max_train_feat.date()}) "
                f">= min test snapshot ({min_test_feat.date()})."
            )
        if max_train_target > min_test_feat:
            raise LeakageError(
                f"[Fold {fold_id}] Target-window leakage: max train target date "
                f"({max_train_target.date()}) > min test feature date ({min_test_feat.date()})."
            )


def assert_graph_integrity_and_isolation(
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    num_nodes: int,
    node_boroughs: Sequence[str] | None = None,
    holdout_boroughs: Sequence[str] | None = None,
    require_no_holdout_nodes: bool = False,
) -> None:
    """Verify sparse graph bounds, no self-loops, finite weights, and optional hold-out exclusion."""
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise LeakageError(f"Expected edge_index shape [2, E], got {edge_index.shape}.")
    num_edges = edge_index.shape[1]
    if edge_attr.shape[0] != num_edges:
        raise LeakageError(
            f"edge_attr rows ({edge_attr.shape[0]}) != num_edges ({num_edges})."
        )
    if num_edges > 0:
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes:
            raise LeakageError("edge_index contains out-of-range node indices.")
        if np.any(edge_index[0] == edge_index[1]):
            raise LeakageError("Graph contains self-loops.")
        if not np.all(np.isfinite(edge_attr)):
            raise LeakageError("edge_attr contains NaN or Inf values.")
        # First column is DCA weight w_ij >= 0
        if np.any(edge_attr[:, 0] < 0.0):
            raise LeakageError("Negative DCA edge weights detected.")

    if require_no_holdout_nodes and node_boroughs is not None and holdout_boroughs:
        holdout_set = set(holdout_boroughs)
        leaked = [b for b in node_boroughs if b in holdout_set]
        if leaked:
            raise LeakageError(
                f"Hold-out borough leakage in in-domain graph: {len(leaked)} hold-out node(s) found."
            )
