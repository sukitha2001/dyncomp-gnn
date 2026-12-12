"""Phase 3A: Gold Layer — Rolling-Origin Temporal & Zero-Shot Spatial Splits.

Locks reproducible, strictly leak-free experimental splits:
  - Zero-shot spatial hold-out boroughs (configured in configs/pipeline.yaml) are
    completely excluded from training and validation across all folds (RQ2).
  - Rolling-origin temporal folds guarantee max(train_target_date) <= min(test_feature_date).
  - When a fold has a single train transition (e.g., 3 priced snapshots -> 2 transitions),
    train/val is deterministically split by host_id hash (85/15) on in-domain boroughs so
    no host ever spans both train and validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import load_yaml, read_parquet_df, set_global_seed, write_parquet_df
from src.utils.leakage import (
    assert_rolling_origin_order,
    assert_temporal_target_ordering,
    assert_zero_shot_spatial_isolation,
)


def _deterministic_group_bucket(group_val: Any, seed: int = 42) -> float:
    """Map a host/listing identifier deterministically to [0, 1)."""
    payload = f"{seed}:{group_val}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def build_rolling_origin_splits(
    panel_df: pd.DataFrame,
    holdout_boroughs: list[str],
    val_fraction_when_single_train: float = 0.15,
    cal_fraction_in_test: float = 0.30,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct locked rolling-origin temporal + zero-shot spatial split assignments."""
    df = panel_df.copy()
    df["snapshot_date_str"] = pd.to_datetime(df["snapshot_date"]).dt.strftime("%Y-%m-%d")
    snapshot_dates = sorted(df["snapshot_date_str"].unique().tolist())

    if len(snapshot_dates) < 2:
        raise ValueError(
            f"Need at least 2 priced snapshots to form forecast transitions, got {snapshot_dates}."
        )

    transitions = [
        (snapshot_dates[i], snapshot_dates[i + 1]) for i in range(len(snapshot_dates) - 1)
    ]
    num_transitions = len(transitions)

    # Define rolling-origin folds:
    # - 2 transitions (3 snapshots): 1 fold: train/val on trans[0], test on trans[1]
    # - >= 3 transitions (>=4 snapshots): expanding rolling-origin folds with dedicated
    #   temporal train, temporal val, and temporal test transitions.
    fold_specs: list[dict[str, Any]] = []
    if num_transitions == 1:
        fold_specs.append(
            {
                "fold_id": 0,
                "mode": "single_transition_spatial_split",
                "train_transitions": [transitions[0]],
                "val_transitions": [],
                "test_transitions": [transitions[0]],
            }
        )
    elif num_transitions == 2:
        fold_specs.append(
            {
                "fold_id": 0,
                "mode": "rolling_origin_2step_host_val",
                "train_transitions": [transitions[0]],
                "val_transitions": [],  # carved by host_id group split from train_transitions
                "test_transitions": [transitions[1]],
            }
        )
    else:
        for test_idx in range(2, num_transitions):
            fold_specs.append(
                {
                    "fold_id": len(fold_specs),
                    "mode": "expanding_rolling_origin",
                    "train_transitions": transitions[: test_idx - 1],
                    "val_transitions": [transitions[test_idx - 1]],
                    "test_transitions": [transitions[test_idx]],
                }
            )

    holdout_set = set(holdout_boroughs)
    # Build matched transition pairs (only listings present at both t and t_next have targets)
    pair_frames: dict[tuple[str, str], pd.DataFrame] = {}
    for t_cur, t_next in transitions:
        cur_cols = ["listing_id", "neighbourhood_cleansed", "room_type", "price_gbp"]
        if "host_id" in df.columns:
            cur_cols.append("host_id")
        cur_df = (
            df.loc[df["snapshot_date_str"] == t_cur, cur_cols]
            .drop_duplicates(subset=["listing_id"])
            .copy()
        )
        next_ids = set(
            df.loc[df["snapshot_date_str"] == t_next, "listing_id"].drop_duplicates().tolist()
        )
        matched = cur_df[cur_df["listing_id"].isin(next_ids)].copy()
        matched["snapshot_date"] = pd.Timestamp(t_cur).date()
        matched["target_snapshot_date"] = pd.Timestamp(t_next).date()
        matched["is_holdout_borough"] = matched["neighbourhood_cleansed"].isin(holdout_set)
        if "host_id" not in matched.columns:
            matched["host_id"] = matched["listing_id"]
        matched["group_key"] = matched["host_id"].fillna(matched["listing_id"]).astype(np.int64)
        pair_frames[(t_cur, t_next)] = matched

    assignment_frames: list[pd.DataFrame] = []
    manifest_folds: list[dict[str, Any]] = []

    for spec in fold_specs:
        fold_id = spec["fold_id"]
        fold_parts: list[pd.DataFrame] = []

        # 1. Train (and host-grouped val when val_transitions is empty)
        for trans in spec["train_transitions"]:
            part = pair_frames[trans].copy()
            part["fold_id"] = fold_id

            if not spec["val_transitions"]:
                # Deterministic host-grouped split on in-domain boroughs; hold-out excluded from train/val
                buckets = part["group_key"].map(lambda g: _deterministic_group_bucket(g, seed=seed))
                roles = np.where(
                    part["is_holdout_borough"],
                    "excluded_holdout",
                    np.where(buckets < val_fraction_when_single_train, "val", "train"),
                )
            else:
                roles = np.where(part["is_holdout_borough"], "excluded_holdout", "train")

            part["split_role"] = roles
            part["is_conformal_cal"] = part["split_role"] == "val"
            fold_parts.append(part)

        # 2. Dedicated temporal validation transitions (when >= 3 transitions exist)
        for trans in spec["val_transitions"]:
            part = pair_frames[trans].copy()
            part["fold_id"] = fold_id
            part["split_role"] = np.where(part["is_holdout_borough"], "excluded_holdout", "val")
            part["is_conformal_cal"] = part["split_role"] == "val"
            fold_parts.append(part)

        # 3. Test transitions (both in-domain and zero-shot hold-out boroughs!)
        if spec["mode"] != "single_transition_spatial_split":
            for trans in spec["test_transitions"]:
                part = pair_frames[trans].copy()
                part["fold_id"] = fold_id
                part["split_role"] = np.where(
                    part["is_holdout_borough"], "test_zero_shot", "test_in_domain"
                )
                # Reserve a deterministic calibration subset flag for Phase 5 CQR/ACI checks
                buckets = part["group_key"].map(
                    lambda g: _deterministic_group_bucket(g, seed=seed + 1000)
                )
                part["is_conformal_cal"] = (
                    (part["split_role"] == "test_in_domain") & (buckets < cal_fraction_in_test)
                )
                fold_parts.append(part)

        fold_df = pd.concat(fold_parts, ignore_index=True)

        # Enforce zero-leakage invariants on every fold before accepting!
        assert_temporal_target_ordering(fold_df)
        assert_zero_shot_spatial_isolation(fold_df, holdout_boroughs=holdout_boroughs)
        if spec["mode"] != "single_transition_spatial_split":
            assert_rolling_origin_order(fold_df)

        role_counts = fold_df["split_role"].value_counts().to_dict()
        manifest_folds.append(
            {
                "fold_id": fold_id,
                "mode": spec["mode"],
                "train_transitions": [list(t) for t in spec["train_transitions"]],
                "val_transitions": [list(t) for t in spec["val_transitions"]],
                "test_transitions": [list(t) for t in spec["test_transitions"]],
                "role_counts": {k: int(v) for k, v in sorted(role_counts.items())},
            }
        )
        assignment_frames.append(fold_df)

    all_assignments = pd.concat(assignment_frames, ignore_index=True)
    keep_cols = [
        "fold_id",
        "snapshot_date",
        "target_snapshot_date",
        "listing_id",
        "neighbourhood_cleansed",
        "is_holdout_borough",
        "split_role",
        "is_conformal_cal",
    ]
    all_assignments = all_assignments[keep_cols].reset_index(drop=True)

    manifest = {
        "layer": "gold_splits",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "priced_snapshots": snapshot_dates,
        "transitions": [list(t) for t in transitions],
        "zero_shot_holdout_boroughs": list(holdout_boroughs),
        "num_folds": len(manifest_folds),
        "folds": manifest_folds,
    }
    return all_assignments, manifest


def run_gold_splits(config_path: str | Path) -> dict[str, Any]:
    """Build and lock Gold rolling-origin + zero-shot borough splits."""
    t0 = time.perf_counter()
    pipeline_cfg = load_yaml(config_path)
    seed = set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    paths_cfg = pipeline_cfg.get("paths", {})
    silver_dir = Path(paths_cfg.get("silver_dir", "data/silver"))
    gold_dir = Path(paths_cfg.get("gold_dir", "data/gold"))
    gold_dir.mkdir(parents=True, exist_ok=True)

    holdout_boroughs = pipeline_cfg.get("splits", {}).get("zero_shot_holdout_boroughs", [])
    panel_df = read_parquet_df(silver_dir / "listings_panel.parquet")

    print("=== Phase 3A: Gold Rolling-Origin & Zero-Shot Spatial Splits ===")
    assignments_df, manifest = build_rolling_origin_splits(
        panel_df=panel_df,
        holdout_boroughs=holdout_boroughs,
        seed=seed,
    )

    assign_path = write_parquet_df(assignments_df, gold_dir / "split_assignments.parquet")
    manifest["assignments_path"] = str(assign_path)
    manifest["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    manifest_path = gold_dir / "splits.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    for fold in manifest["folds"]:
        print(
            f"  - Fold {fold['fold_id']} ({fold['mode']}): "
            f"train={fold['train_transitions']} | test={fold['test_transitions']}"
        )
        print(f"    role counts: {fold['role_counts']}")
    print(f"Zero-shot hold-out boroughs locked: {holdout_boroughs}")
    print(f"Saved {assign_path} and {manifest_path} ({manifest['elapsed_sec']:.1f}s).")
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 3A: Gold Temporal & Spatial Splits")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_gold_splits(args.config)


if __name__ == "__main__":
    main()
