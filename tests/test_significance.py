"""Unit tests for Phase 6A Diebold-Mariano statistical significance tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.significance import (
    align_and_compare_dm,
    diebold_mariano_from_losses,
    diebold_mariano_test,
    newey_west_long_run_variance,
    per_obs_winkler_loss,
)


def test_dm_detects_significantly_better_model() -> None:
    rng = np.random.default_rng(42)
    n = 500
    y = rng.normal(150.0, 20.0, size=n)
    pred_good = y + rng.normal(0.0, 5.0, size=n)
    pred_bad = y + rng.normal(0.0, 15.0, size=n)

    res = diebold_mariano_test(y, pred_good, pred_bad, loss="ae", horizon=1)
    assert res["dm_stat"] < -5.0
    assert res["p_value"] < 0.001
    assert res["significant_0_05"] is True
    assert res["better_model"] == "model_a"
    assert res["stars"] == "***"


def test_dm_identical_forecasts_return_tie() -> None:
    y = np.array([100.0, 120.0, 140.0, 160.0, 180.0])
    pred = np.array([105.0, 118.0, 142.0, 155.0, 182.0])
    res = diebold_mariano_test(y, pred, pred, loss="se", horizon=1)
    assert res["dm_stat"] == 0.0
    assert res["p_value"] == 1.0
    assert res["significant_0_05"] is False
    assert res["better_model"] == "tie"


def test_dm_winkler_and_newey_west_hac() -> None:
    rng = np.random.default_rng(7)
    n = 400
    y = rng.normal(100.0, 10.0, size=n)
    # Narrow accurate intervals vs overly wide uncalibrated intervals (with realistic variance)
    w_a = rng.uniform(10.0, 14.0, size=n)
    w_b = rng.uniform(30.0, 40.0, size=n)
    loss_a = per_obs_winkler_loss(y, y - w_a, y + w_a, alpha=0.10)
    loss_b = per_obs_winkler_loss(y, y - w_b, y + w_b, alpha=0.10)

    lrv = newey_west_long_run_variance(loss_a - loss_b, max_lag=3)
    assert lrv >= 0.0

    res = diebold_mariano_from_losses(loss_a, loss_b, horizon=2, max_lag=3, hln_correction=True)
    assert res["dm_stat"] < 0.0
    assert res["significant_0_05"] is True
    assert res["better_model"] == "model_a"


def test_align_and_compare_dm_handles_shuffling() -> None:
    df_a = pd.DataFrame(
        {
            "snapshot_date": ["2026-06-19"] * 50,
            "listing_id": np.arange(1, 51),
            "y_true_gbp": np.full(50, 100.0),
            "pred_q50_gbp": np.full(50, 102.0) + np.linspace(-1.0, 1.0, 50),
        }
    )
    df_b = pd.DataFrame(
        {
            "snapshot_date": ["2026-06-19"] * 50,
            "listing_id": np.arange(50, 0, -1),  # reversed order!
            "y_true_gbp": np.full(50, 100.0),
            "pred_q50_gbp": np.full(50, 120.0),
        }
    )
    res = align_and_compare_dm(df_a, df_b, loss="ae")
    assert res["n"] == 50
    assert res["dm_stat"] < -10.0
    assert res["significant_0_05"] is True
