"""Phase 3B: Gold Layer — Strictly As-of-t Lag Features, t+Delta Targets & Train-Only Scaling.

Constructs the Gold feature table (data/gold/features.parquet):
  - Joins Silver clean listings panel with strictly as-of-t RDSS sentiment states.
  - Builds strictly backward-looking (snapshot < t) lag features from full Silver history.
  - Attaches targets strictly from the next snapshot t + Delta (target_snapshot_date > t).
  - Fits missing-value fill values and StandardScaler parameters strictly on Fold 0 'train'
    rows (excluding val, test_in_domain, and zero-shot hold-out boroughs).
  - Enforces automated anti-leakage assertions from src/utils/leakage.py.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import load_yaml, read_parquet_df, set_global_seed, write_parquet_df
from src.utils.leakage import (
    assert_no_future_timestamps,
    assert_no_target_columns_in_features,
    assert_temporal_target_ordering,
)

ROOM_TYPE_CATEGORIES = [
    ("Entire home/apt", "room_entire_home"),
    ("Private room", "room_private_room"),
    ("Hotel room", "room_hotel_room"),
    ("Shared room", "room_shared_room"),
]

# Continuous numeric features that will be standardized using Fold 0 train-only mean/std
CONTINUOUS_FEATURE_COLS = [
    "log_price_gbp",
    "asof_borough_type_log_price_median",
    "rel_log_price_vs_borough_type",
    "lag1_log_price_gbp",
    "log_price_delta_lag1",
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms_num",
    "log_minimum_nights",
    "log_host_tenure_days",
    "cal_avail_rate_30d",
    "cal_avail_rate_60d",
    "cal_avail_rate_90d",
    "cal_avail_rate_365d",
    "cal_booking_pressure_30d",
    "cal_booking_pressure_90d",
    "cal_day_transitions_90d",
    "booking_pickup_rate_90d",
    "lag1_cal_avail_rate_30d",
    "cal_avail_30d_delta_lag1",
    "log_num_reviews",
    "number_of_reviews_ltm",
    "review_scores_rating",
    "review_scores_cleanliness",
    "review_scores_location",
    "review_scores_value",
    "reviews_per_month",
    "rdss_score",
    "rdss_lambda",
    "rdss_eff_mass",
    "rdss_prior",
    "lag1_rdss_score",
    "rdss_delta_lag1",
    "snap_month_sin",
    "snap_month_cos",
]

BINARY_FEATURE_COLS = [
    "room_entire_home",
    "room_private_room",
    "room_hotel_room",
    "room_shared_room",
    "is_shared_bath",
    "host_is_superhost",
    "has_lag1_price",
    "has_lag1_cal",
    "has_booking_pickup",
    "has_review_rating",
    "accommodates_was_missing",
    "bedrooms_was_missing",
    "beds_was_missing",
    "bathrooms_num_was_missing",
]

ALL_FEATURE_COLS = CONTINUOUS_FEATURE_COLS + BINARY_FEATURE_COLS


def build_gold_features(
    panel_clean_df: pd.DataFrame,
    rdss_df: pd.DataFrame,
    panel_full_df: pd.DataFrame | None = None,
    holdout_boroughs: list[str] | None = None,
) -> pd.DataFrame:
    """Assemble strictly as-of-t features and t+Delta targets from Silver tables."""
    df = panel_clean_df.copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"]).dt.normalize()
    holdout_set = set(holdout_boroughs or [])

    # 1. Join strictly as-of-t RDSS sentiment states
    rdss = rdss_df.copy()
    rdss["snapshot_date"] = pd.to_datetime(rdss["snapshot_date"]).dt.normalize()
    rdss_cols = [
        "snapshot_date",
        "listing_id",
        "rdss_score",
        "rdss_raw_mean",
        "rdss_eff_mass",
        "rdss_lambda",
        "rdss_prior",
        "rdss_review_count_asof_t",
        "rdss_days_since_last_review",
    ]
    df = df.merge(rdss[rdss_cols], on=["snapshot_date", "listing_id"], how="left")
    df["rdss_score"] = df["rdss_score"].fillna(0.0)
    df["rdss_lambda"] = df["rdss_lambda"].fillna(0.0)
    df["rdss_eff_mass"] = df["rdss_eff_mass"].fillna(0.0)
    df["rdss_prior"] = df["rdss_prior"].fillna(0.0)

    # 2. Compute strictly backward-looking lag-1 features from full history (snapshot < t)
    if panel_full_df is not None and len(panel_full_df) > 0:
        hist = panel_full_df[
            ["snapshot_date", "listing_id", "cal_avail_rate_30d", "cal_booking_pressure_90d"]
        ].copy()
        hist["snapshot_date"] = pd.to_datetime(hist["snapshot_date"]).dt.normalize()
        hist = hist.sort_values(["listing_id", "snapshot_date"]).drop_duplicates(
            subset=["listing_id", "snapshot_date"], keep="last"
        )
        hist["lag1_snapshot_date"] = hist.groupby("listing_id")["snapshot_date"].shift(1)
        hist["lag1_cal_avail_rate_30d"] = hist.groupby("listing_id")["cal_avail_rate_30d"].shift(1)
        df = df.merge(
            hist[["snapshot_date", "listing_id", "lag1_snapshot_date", "lag1_cal_avail_rate_30d"]],
            on=["snapshot_date", "listing_id"],
            how="left",
        )
    else:
        df["lag1_snapshot_date"] = pd.NaT
        df["lag1_cal_avail_rate_30d"] = np.nan

    # Lag-1 priced & RDSS features strictly from previous priced snapshot (< t)
    df = df.sort_values(["listing_id", "snapshot_date"]).reset_index(drop=True)
    df["lag1_log_price_gbp"] = df.groupby("listing_id")["log_price_gbp"].shift(1)
    df["lag1_rdss_score"] = df.groupby("listing_id")["rdss_score"].shift(1)

    df["has_lag1_price"] = df["lag1_log_price_gbp"].notna().astype(np.float32)
    df["has_lag1_cal"] = df["lag1_cal_avail_rate_30d"].notna().astype(np.float32)
    df["has_booking_pickup"] = df["booking_pickup_rate_90d"].notna().astype(np.float32)
    df["has_review_rating"] = df["review_scores_rating"].notna().astype(np.float32)

    # Fallback lag1 to current when no prior snapshot exists (explicitly flagged via has_lag1_*)
    df["lag1_log_price_gbp"] = df["lag1_log_price_gbp"].fillna(df["log_price_gbp"])
    df["log_price_delta_lag1"] = df["log_price_gbp"] - df["lag1_log_price_gbp"]

    df["lag1_cal_avail_rate_30d"] = df["lag1_cal_avail_rate_30d"].fillna(df["cal_avail_rate_30d"])
    df["cal_avail_30d_delta_lag1"] = df["cal_avail_rate_30d"] - df["lag1_cal_avail_rate_30d"]

    df["lag1_rdss_score"] = df["lag1_rdss_score"].fillna(df["rdss_score"])
    df["rdss_delta_lag1"] = df["rdss_score"] - df["lag1_rdss_score"]

    # 3. Strictly as-of-t market anchor: (snapshot_date, borough, room_type) median log price
    # Uses ONLY observed prices at snapshot_date t (zero future leakage!).
    asof_br_med = df.groupby(["snapshot_date", "neighbourhood_cleansed", "room_type"])[
        "log_price_gbp"
    ].transform("median")
    asof_b_med = df.groupby(["snapshot_date", "neighbourhood_cleansed"])[
        "log_price_gbp"
    ].transform("median")
    # Global snapshot fallback strictly from non-holdout boroughs
    non_holdout_snap_med = (
        df[~df["neighbourhood_cleansed"].isin(holdout_set)]
        .groupby("snapshot_date")["log_price_gbp"]
        .median()
    )
    df["asof_borough_type_log_price_median"] = (
        asof_br_med.combine_first(asof_b_med)
        .combine_first(df["snapshot_date"].map(non_holdout_snap_med))
    )
    df["rel_log_price_vs_borough_type"] = (
        df["log_price_gbp"] - df["asof_borough_type_log_price_median"]
    )

    # 4. Log-stabilized skewed counts & cyclic seasonality
    df["log_minimum_nights"] = np.log1p(df["minimum_nights"].clip(lower=0))
    df["log_host_tenure_days"] = np.log1p(df["host_tenure_days"].clip(lower=0))
    df["log_num_reviews"] = np.log1p(df["number_of_reviews"].fillna(0).clip(lower=0))
    df["number_of_reviews_ltm"] = df["number_of_reviews_ltm"].fillna(0).clip(lower=0)

    snap_month = df["snapshot_date"].dt.month.astype(np.float64)
    df["snap_month_sin"] = np.sin(2.0 * math.pi * snap_month / 12.0)
    df["snap_month_cos"] = np.cos(2.0 * math.pi * snap_month / 12.0)

    # Room type one-hot indicators
    for cat_val, col_name in ROOM_TYPE_CATEGORIES:
        df[col_name] = (df["room_type"] == cat_val).astype(np.float32)

    # Ensure missingness indicator columns exist even on synthetic test inputs
    for miss_col in (
        "accommodates_was_missing",
        "bedrooms_was_missing",
        "beds_was_missing",
        "bathrooms_num_was_missing",
    ):
        if miss_col not in df.columns:
            df[miss_col] = 0.0

    # 5. Attach strictly future targets from the next chronological snapshot t_next > t
    unique_dates = sorted(df["snapshot_date"].unique().tolist())
    next_date_map = {unique_dates[i]: unique_dates[i + 1] for i in range(len(unique_dates) - 1)}
    df["expected_next_snapshot"] = df["snapshot_date"].map(next_date_map)

    future_lookup = df[["snapshot_date", "listing_id", "price_gbp", "log_price_gbp"]].rename(
        columns={
            "snapshot_date": "target_snapshot_date",
            "price_gbp": "target_price_gbp",
            "log_price_gbp": "target_log_price_gbp",
        }
    )

    df = df.merge(
        future_lookup,
        left_on=["expected_next_snapshot", "listing_id"],
        right_on=["target_snapshot_date", "listing_id"],
        how="left",
    )
    df = df.drop(columns=["expected_next_snapshot"])
    df["has_target"] = df["target_price_gbp"].notna()
    df["target_log_price_delta"] = df["target_log_price_gbp"] - df["log_price_gbp"]
    df["target_horizon_days"] = (
        pd.to_datetime(df["target_snapshot_date"]) - df["snapshot_date"]
    ).dt.days

    # 6. Automated Anti-Leakage Assertions
    assert_no_target_columns_in_features(ALL_FEATURE_COLS)
    assert_temporal_target_ordering(df, "snapshot_date", "target_snapshot_date")
    assert_no_future_timestamps(
        df, asof_col="snapshot_date", timestamp_cols=("lag1_snapshot_date", "host_since")
    )

    # Normalize dates back to Python date objects for clean Parquet storage
    df["snapshot_date"] = df["snapshot_date"].dt.date
    df["target_snapshot_date"] = pd.to_datetime(df["target_snapshot_date"]).dt.date

    return df.reset_index(drop=True)


def fit_and_apply_train_scaler(
    features_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    fold_id: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit imputation medians & StandardScaler strictly on Fold 0 train rows, then transform all."""
    df = features_df.copy()
    sp = splits_df[splits_df["fold_id"] == fold_id].copy()
    sp["snapshot_date"] = pd.to_datetime(sp["snapshot_date"]).dt.date

    train_keys = sp.loc[sp["split_role"] == "train", ["snapshot_date", "listing_id"]].drop_duplicates()
    if len(train_keys) == 0:
        raise ValueError(f"No train rows found for fold_id={fold_id}!")

    train_mask = df.set_index(["snapshot_date", "listing_id"]).index.isin(
        train_keys.set_index(["snapshot_date", "listing_id"]).index
    )
    train_sub = df.loc[train_mask]

    fill_medians: dict[str, float] = {}
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    zero_var_cols: list[str] = []
    scaled_cols_data: dict[str, np.ndarray] = {}

    for col in CONTINUOUS_FEATURE_COLS:
        med = float(train_sub[col].median())
        if not np.isfinite(med):
            med = 0.0
        fill_medians[col] = med
        df[col] = df[col].fillna(med).astype(np.float64)

        mu = float(df.loc[train_mask, col].mean())
        sigma = float(df.loc[train_mask, col].std(ddof=0))
        if not np.isfinite(sigma) or sigma < 1e-8:
            # Zero-variance in train: zero out so models cannot extrapolate unlearned weights
            zero_var_cols.append(col)
            means[col] = mu
            stds[col] = 0.0
            scaled_cols_data[f"scaled__{col}"] = np.zeros(len(df), dtype=np.float32)
        else:
            means[col] = mu
            stds[col] = sigma
            scaled_cols_data[f"scaled__{col}"] = np.clip(
                (df[col].to_numpy() - mu) / sigma, -10.0, 10.0
            ).astype(np.float32)

    for col in BINARY_FEATURE_COLS:
        df[col] = df[col].fillna(0.0).astype(np.float32)
        b_std = float(df.loc[train_mask, col].std(ddof=0))
        if not np.isfinite(b_std) or b_std < 1e-8:
            zero_var_cols.append(col)
            scaled_cols_data[f"scaled__{col}"] = np.zeros(len(df), dtype=np.float32)
        else:
            scaled_cols_data[f"scaled__{col}"] = df[col].to_numpy(dtype=np.float32)

    df = pd.concat([df, pd.DataFrame(scaled_cols_data, index=df.index)], axis=1)

    scaler_payload = {
        "fold_id": int(fold_id),
        "train_row_count": int(train_mask.sum()),
        "continuous_columns": list(CONTINUOUS_FEATURE_COLS),
        "binary_columns": list(BINARY_FEATURE_COLS),
        "all_feature_columns": list(ALL_FEATURE_COLS),
        "scaled_feature_columns": [f"scaled__{c}" for c in ALL_FEATURE_COLS],
        "zero_variance_train_columns": zero_var_cols,
        "fill_medians": {k: round(v, 6) for k, v in fill_medians.items()},
        "means": {k: round(v, 6) for k, v in means.items()},
        "stds": {k: round(v, 6) for k, v in stds.items()},
    }
    return df, scaler_payload


def run_gold_features(config_path: str | Path) -> dict[str, Any]:
    """Generate Gold feature table, train-only scaler, and feature metadata."""
    t0 = time.perf_counter()
    pipeline_cfg = load_yaml(config_path)
    set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    paths_cfg = pipeline_cfg.get("paths", {})
    silver_dir = Path(paths_cfg.get("silver_dir", "data/silver"))
    gold_dir = Path(paths_cfg.get("gold_dir", "data/gold"))
    gold_dir.mkdir(parents=True, exist_ok=True)

    holdout_boroughs = pipeline_cfg.get("splits", {}).get("zero_shot_holdout_boroughs", [])

    panel_clean = read_parquet_df(silver_dir / "listings_panel.parquet")
    panel_full = read_parquet_df(silver_dir / "listings_panel_full.parquet")
    rdss_df = read_parquet_df(silver_dir / "rdss_sentiment.parquet")
    splits_df = read_parquet_df(gold_dir / "split_assignments.parquet")

    print("=== Phase 3B: Gold Leak-Free Feature Engineering & Train-Only Scaling ===")
    features_df = build_gold_features(
        panel_clean_df=panel_clean,
        rdss_df=rdss_df,
        panel_full_df=panel_full,
        holdout_boroughs=holdout_boroughs,
    )
    features_df, scaler_payload = fit_and_apply_train_scaler(
        features_df=features_df,
        splits_df=splits_df,
        fold_id=0,
    )

    # Verify zero NaNs or Infs in any scaled model feature
    scaled_cols = scaler_payload["scaled_feature_columns"]
    feat_matrix = features_df[scaled_cols].to_numpy(dtype=np.float32)
    assert np.all(np.isfinite(feat_matrix)), "Non-finite value found in scaled Gold features!"

    feat_path = write_parquet_df(features_df, gold_dir / "features.parquet")
    scaler_path = gold_dir / "feature_scaler.json"
    with scaler_path.open("w", encoding="utf-8") as fh:
        json.dump(scaler_payload, fh, indent=2)

    cols_path = gold_dir / "feature_columns.json"
    with cols_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "raw_feature_columns": ALL_FEATURE_COLS,
                "scaled_feature_columns": scaled_cols,
                "num_features": len(ALL_FEATURE_COLS),
            },
            fh,
            indent=2,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    labeled_count = int(features_df["has_target"].sum())
    print(
        f"Gold features built: {len(features_df):,} total rows | "
        f"{labeled_count:,} labeled (t -> t+Delta) rows | "
        f"{len(ALL_FEATURE_COLS)} model features | "
        f"scaler fit strictly on {scaler_payload['train_row_count']:,} Fold-0 train rows ({elapsed:.1f}s)"
    )
    print(f"Saved {feat_path}, {scaler_path}, {cols_path}.")
    return {
        "features_path": str(feat_path),
        "scaler_path": str(scaler_path),
        "total_rows": int(len(features_df)),
        "labeled_rows": labeled_count,
        "num_features": len(ALL_FEATURE_COLS),
        "elapsed_sec": elapsed,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 3B: Gold As-of-t Features & Targets")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_gold_features(args.config)


if __name__ == "__main__":
    main()
