"""Unit tests for Phase 5 Conformalized Quantile Regression (CQR) and ACI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.conformal_aci import (
    apply_cqr_margin,
    compute_cqr_scores,
    conformal_quantile,
    run_online_aci,
    run_static_cqr,
)


def _make_synthetic_quantile_df(
    n: int,
    shift: float = 0.0,
    noise_std: float = 0.20,
    raw_half_width: float = 0.20,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_log = rng.normal(5.0, 0.4, size=n)
    y_true_log = base_log + shift + rng.normal(0.0, noise_std, size=n)
    q50_log = base_log
    q05_log = q50_log - raw_half_width
    q95_log = q50_log + raw_half_width
    return pd.DataFrame(
        {
            "listing_id": np.arange(1, n + 1, dtype=np.int64),
            "snapshot_date": "2026-06-19",
            "y_true_log": y_true_log,
            "y_true_gbp": np.expm1(y_true_log),
            "pred_q05_log": q05_log,
            "pred_q50_log": q50_log,
            "pred_q95_log": q95_log,
            "pred_q05_gbp": np.expm1(q05_log),
            "pred_q50_gbp": np.expm1(q50_log),
            "pred_q95_gbp": np.expm1(q95_log),
        }
    )


def test_cqr_scores_and_monotonic_gbp_equivalence() -> None:
    y_log = np.array([5.0, 4.5, 5.6])
    lo_log = np.array([4.8, 4.7, 5.1])
    hi_log = np.array([5.2, 5.1, 5.4])

    scores = compute_cqr_scores(y_log, lo_log, hi_log)
    # 5.0 inside by 0.2 -> -0.2; 4.5 below lo by 0.2 -> +0.2; 5.6 above hi by 0.2 -> +0.2
    np.testing.assert_allclose(scores, [-0.2, 0.2, 0.2], atol=1e-9)

    q_hat = conformal_quantile(scores, alpha_t=0.10)
    lo_l, hi_l, lo_g, hi_g = apply_cqr_margin(lo_log, hi_log, q_hat)
    cov_log = (y_log >= lo_l - 1e-12) & (y_log <= hi_l + 1e-12)
    cov_gbp = (np.expm1(y_log) >= lo_g - 1e-9) & (np.expm1(y_log) <= hi_g + 1e-9)
    np.testing.assert_array_equal(cov_log, cov_gbp)


def test_static_cqr_achieves_nominal_coverage_under_exchangeability() -> None:
    """Under i.i.d. data, static CQR restores ~90% coverage from overconfident raw intervals."""
    cal_df = _make_synthetic_quantile_df(2000, shift=0.0, noise_std=0.25, raw_half_width=0.20, seed=1)
    test_df = _make_synthetic_quantile_df(2000, shift=0.0, noise_std=0.25, raw_half_width=0.20, seed=2)

    raw_cov = float(
        np.mean(
            (test_df["y_true_gbp"] >= test_df["pred_q05_gbp"])
            & (test_df["y_true_gbp"] <= test_df["pred_q95_gbp"])
        )
    )
    assert raw_cov < 0.70  # intentionally overconfident raw quantiles

    cqr_df, _ = run_static_cqr(cal_df, test_df, alpha=0.10)
    cqr_cov = float(
        np.mean(
            (cqr_df["y_true_gbp"] >= cqr_df["cqr_q05_gbp"])
            & (cqr_df["y_true_gbp"] <= cqr_df["cqr_q95_gbp"])
        )
    )
    assert abs(cqr_cov - 0.90) < 0.02


def test_online_aci_is_strictly_causal() -> None:
    """Mutating future targets at step >= k must have ZERO effect on steps < k."""
    cal_df = _make_synthetic_quantile_df(500, shift=0.0, seed=10)
    eval_a = _make_synthetic_quantile_df(600, shift=0.3, seed=11)
    eval_b = eval_a.copy()
    # Corrupt second half (rows 300..599) drastically
    eval_b.loc[300:, "y_true_log"] += 4.0
    eval_b.loc[300:, "y_true_gbp"] = np.expm1(eval_b.loc[300:, "y_true_log"])

    out_a, traj_a = run_online_aci(cal_df, eval_a, alpha=0.10, eta=0.02, step_batch_size=50)
    out_b, traj_b = run_online_aci(cal_df, eval_b, alpha=0.10, eta=0.02, step_batch_size=50)

    # First 300 rows (6 steps) must be bit-for-bit identical!
    pd.testing.assert_frame_equal(
        out_a.iloc[:300][["aci_alpha_t", "aci_q_margin_log", "aci_q05_gbp", "aci_q95_gbp"]],
        out_b.iloc[:300][["aci_alpha_t", "aci_q_margin_log", "aci_q05_gbp", "aci_q95_gbp"]],
    )
    pd.testing.assert_frame_equal(traj_a.iloc[:6], traj_b.iloc[:6])


def test_online_aci_recovers_coverage_under_distribution_shift() -> None:
    """Under strong temporal mean/variance shift, static CQR under-covers while ACI tracks 90%."""
    cal_df = _make_synthetic_quantile_df(1000, shift=0.0, noise_std=0.15, raw_half_width=0.15, seed=20)
    # Abrupt regime shift: +0.35 log-price shift and 2x volatility
    shifted_test = _make_synthetic_quantile_df(
        4000, shift=0.35, noise_std=0.30, raw_half_width=0.15, seed=21
    )

    cqr_df, _ = run_static_cqr(cal_df, shifted_test, alpha=0.10)
    static_cov = float(
        np.mean(
            (cqr_df["y_true_gbp"] >= cqr_df["cqr_q05_gbp"])
            & (cqr_df["y_true_gbp"] <= cqr_df["cqr_q95_gbp"])
        )
    )
    assert static_cov < 0.70  # Static CQR fails under strong distribution shift

    aci_df, _ = run_online_aci(
        cal_df, shifted_test, alpha=0.10, eta=0.02, step_batch_size=50, window_size=500
    )
    aci_cov = float(
        np.mean(
            (aci_df["y_true_gbp"] >= aci_df["aci_q05_gbp"])
            & (aci_df["y_true_gbp"] <= aci_df["aci_q95_gbp"])
        )
    )
    assert abs(aci_cov - 0.90) <= 0.02
