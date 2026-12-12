"""Unit tests for Phase 3 anti-leakage assertions, splits, and Gold features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.gold.features import (
    ALL_FEATURE_COLS,
    build_gold_features,
    fit_and_apply_train_scaler,
)
from src.gold.splits import build_rolling_origin_splits
from src.utils.leakage import (
    LeakageError,
    assert_no_future_timestamps,
    assert_no_target_columns_in_features,
    assert_rolling_origin_order,
    assert_temporal_target_ordering,
    assert_zero_shot_spatial_isolation,
)


def _synthetic_silver_panel(t2_price_multiplier: float = 1.0, holdout_price: float = 200.0):
    """Create a 3-snapshot synthetic panel with 2 in-domain boroughs + 1 holdout borough."""
    dates = ["2026-03-21", "2026-06-19", "2026-09-17"]
    rows = []
    rdss_rows = []
    for d_idx, snap in enumerate(dates):
        for lid in range(1, 31):
            borough = "Camden" if lid > 24 else ("Westminster" if lid <= 12 else "Hackney")
            base_price = holdout_price if borough == "Camden" else (120.0 + 5.0 * lid)
            price = base_price * (t2_price_multiplier if d_idx == 2 else (1.0 + 0.05 * d_idx))
            rows.append(
                {
                    "snapshot_date": pd.Timestamp(snap),
                    "listing_id": lid,
                    "host_id": lid,
                    "neighbourhood_cleansed": borough,
                    "latitude": 51.50 + 0.001 * lid,
                    "longitude": -0.12 + 0.001 * lid,
                    "room_type": "Entire home/apt" if lid % 2 == 0 else "Private room",
                    "price_gbp": price,
                    "log_price_gbp": float(np.log1p(price)),
                    "accommodates": 2.0 + (lid % 4),
                    "bedrooms": 1.0 + (lid % 2),
                    "beds": 1.0 + (lid % 3),
                    "bathrooms_num": 1.0,
                    "is_shared_bath": 0,
                    "minimum_nights": 2.0,
                    "maximum_nights": 30.0,
                    "host_is_superhost": lid % 2,
                    "host_since": pd.Timestamp("2022-01-01"),
                    "host_tenure_days": float((pd.Timestamp(snap) - pd.Timestamp("2022-01-01")).days),
                    "cal_avail_rate_30d": 0.5,
                    "cal_avail_rate_60d": 0.55,
                    "cal_avail_rate_90d": 0.6,
                    "cal_avail_rate_365d": 0.7,
                    "cal_booking_pressure_30d": 0.5,
                    "cal_booking_pressure_90d": 0.4,
                    "cal_day_transitions_90d": 4.0,
                    "booking_pickup_rate_90d": 0.2 if d_idx > 0 else np.nan,
                    "number_of_reviews": 10.0 + d_idx,
                    "number_of_reviews_ltm": 4.0,
                    "review_scores_rating": 4.7,
                    "review_scores_cleanliness": 4.8,
                    "review_scores_location": 4.9,
                    "review_scores_value": 4.6,
                    "reviews_per_month": 0.8,
                }
            )
            rdss_rows.append(
                {
                    "snapshot_date": pd.Timestamp(snap),
                    "listing_id": lid,
                    "rdss_score": 0.4 + 0.01 * d_idx,
                    "rdss_raw_mean": 0.4 + 0.01 * d_idx,
                    "rdss_eff_mass": 3.0,
                    "rdss_lambda": 0.375,
                    "rdss_prior": 0.4,
                    "rdss_review_count_asof_t": 5,
                    "rdss_days_since_last_review": 12.0,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(rdss_rows)


def test_temporal_target_ordering_catches_leakage() -> None:
    bad_df = pd.DataFrame(
        {
            "snapshot_date": ["2026-06-19", "2026-06-19"],
            "target_snapshot_date": ["2026-09-17", "2026-06-19"],  # same-day target -> leak!
        }
    )
    with pytest.raises(LeakageError):
        assert_temporal_target_ordering(bad_df)


def test_future_timestamp_assertion_catches_leakage() -> None:
    bad_df = pd.DataFrame(
        {
            "snapshot_date": ["2026-06-19"],
            "last_review": ["2026-06-20"],  # 1 day in the future!
        }
    )
    with pytest.raises(LeakageError):
        assert_no_future_timestamps(bad_df, timestamp_cols=("last_review",))


def test_forbidden_target_columns_in_features() -> None:
    assert_no_target_columns_in_features(ALL_FEATURE_COLS)
    with pytest.raises(LeakageError):
        assert_no_target_columns_in_features(["log_price_gbp", "target_log_price_gbp"])


def test_zero_shot_spatial_isolation_catches_holdout_in_train() -> None:
    bad_splits = pd.DataFrame(
        {
            "neighbourhood_cleansed": ["Westminster", "Camden"],
            "split_role": ["train", "train"],
        }
    )
    with pytest.raises(LeakageError):
        assert_zero_shot_spatial_isolation(bad_splits, holdout_boroughs=["Camden"])


def test_rolling_origin_order_catches_window_overlap() -> None:
    bad_folds = pd.DataFrame(
        {
            "fold_id": [0, 0],
            "snapshot_date": ["2026-03-21", "2026-05-01"],
            "target_snapshot_date": ["2026-06-19", "2026-08-01"],  # train target > test feature!
            "split_role": ["train", "test_in_domain"],
        }
    )
    with pytest.raises(LeakageError):
        assert_rolling_origin_order(bad_folds)


def test_gold_pipeline_invariance_to_future_targets_and_holdout_boroughs() -> None:
    """Mutating future t2 prices or hold-out borough prices must not change train scaler or t0 features."""
    panel_a, rdss_a = _synthetic_silver_panel(t2_price_multiplier=1.0, holdout_price=200.0)
    panel_b, rdss_b = _synthetic_silver_panel(t2_price_multiplier=5.0, holdout_price=4000.0)

    splits_a, _ = build_rolling_origin_splits(panel_a, holdout_boroughs=["Camden"], seed=42)
    splits_b, _ = build_rolling_origin_splits(panel_b, holdout_boroughs=["Camden"], seed=42)

    # Confirm zero Camden rows in train or val
    assert_zero_shot_spatial_isolation(splits_a, holdout_boroughs=["Camden"])
    assert_rolling_origin_order(splits_a)
    assert (splits_a[splits_a["split_role"] == "test_zero_shot"]["neighbourhood_cleansed"] == "Camden").all()

    feat_a = build_gold_features(panel_a, rdss_a, panel_a, holdout_boroughs=["Camden"])
    feat_b = build_gold_features(panel_b, rdss_b, panel_b, holdout_boroughs=["Camden"])

    scaled_a, scaler_a = fit_and_apply_train_scaler(feat_a, splits_a, fold_id=0)
    scaled_b, scaler_b = fit_and_apply_train_scaler(feat_b, splits_b, fold_id=0)

    # Train scaler parameters must be bit-for-bit identical despite massive changes to t2 & Camden!
    assert scaler_a["means"] == scaler_b["means"]
    assert scaler_a["stds"] == scaler_b["stds"]
    assert scaler_a["fill_medians"] == scaler_b["fill_medians"]

    # In-domain features at t0 (2026-03-21) must be identical despite changing t2 prices
    t0_in_a = scaled_a[
        (scaled_a["snapshot_date"] == pd.Timestamp("2026-03-21").date())
        & (scaled_a["neighbourhood_cleansed"] != "Camden")
    ][scaler_a["scaled_feature_columns"]].reset_index(drop=True)
    t0_in_b = scaled_b[
        (scaled_b["snapshot_date"] == pd.Timestamp("2026-03-21").date())
        & (scaled_b["neighbourhood_cleansed"] != "Camden")
    ][scaler_b["scaled_feature_columns"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(t0_in_a, t0_in_b)
