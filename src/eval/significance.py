"""Phase 6A: Statistical Significance Testing — Diebold-Mariano Test (Newey-West HAC + HLN).

Provides two-sided Diebold-Mariano tests comparing forecast loss differentials
d_t = L(e_{A,t}) - L(e_{B,t}) with:
  - Newey-West Heteroskedasticity and Autocorrelation Consistent (HAC) variance (Bartlett kernel)
  - Harvey-Leybourne-Newbold (1997) finite-sample Student-t correction
  - Support for point errors (MAE / MSE) and direct per-observation interval losses (Winkler)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def newey_west_long_run_variance(d: np.ndarray, max_lag: int = 0) -> float:
    """Compute Newey-West HAC long-run variance estimate using Bartlett kernel weights."""
    x = np.asarray(d, dtype=np.float64)
    n = len(x)
    if n < 2:
        return 0.0
    xc = x - np.mean(x)
    gamma_0 = float(np.dot(xc, xc) / n)
    if max_lag <= 0:
        return max(gamma_0, 0.0)

    lrv = gamma_0
    lag_cap = min(int(max_lag), n - 1)
    for k in range(1, lag_cap + 1):
        weight = 1.0 - (k / (lag_cap + 1.0))
        gamma_k = float(np.dot(xc[k:], xc[:-k]) / n)
        lrv += 2.0 * weight * gamma_k

    # Guard against rare negative HAC estimates on tiny samples
    return max(lrv, 1e-18) if gamma_0 > 0 else 0.0


def diebold_mariano_from_losses(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    horizon: int = 1,
    max_lag: int | None = None,
    hln_correction: bool = True,
) -> dict[str, Any]:
    """Run Diebold-Mariano test directly on per-observation loss vectors (loss_a vs. loss_b).

    Convention:
      d = loss_a - loss_b
      dm_stat < 0 => Model A has strictly lower loss than Model B (Model A is better).
    """
    la = np.asarray(loss_a, dtype=np.float64)
    lb = np.asarray(loss_b, dtype=np.float64)
    if la.shape != lb.shape:
        raise ValueError(f"Loss arrays must have identical shape, got {la.shape} vs {lb.shape}.")
    valid = np.isfinite(la) & np.isfinite(lb)
    la, lb = la[valid], lb[valid]
    n = len(la)
    if n < 3:
        raise ValueError(f"Need at least 3 paired observations for DM test, got {n}.")

    d = la - lb
    mean_diff = float(np.mean(d))
    lag = max(int(horizon) - 1, 0) if max_lag is None else max(int(max_lag), 0)
    lrv = newey_west_long_run_variance(d, max_lag=lag)

    if abs(mean_diff) <= 1e-15:
        return {
            "n": int(n),
            "mean_loss_a": round(float(np.mean(la)), 6),
            "mean_loss_b": round(float(np.mean(lb)), 6),
            "mean_diff_a_minus_b": round(mean_diff, 6),
            "dm_stat": 0.0,
            "p_value": 1.0,
            "significant_0_05": False,
            "stars": "",
            "better_model": "tie",
        }
    if lrv <= 1e-18:
        dm_stat = float("-inf") if mean_diff < 0 else float("inf")
        return {
            "n": int(n),
            "mean_loss_a": round(float(np.mean(la)), 6),
            "mean_loss_b": round(float(np.mean(lb)), 6),
            "mean_diff_a_minus_b": round(mean_diff, 6),
            "dm_stat": dm_stat,
            "p_value": 0.0,
            "significant_0_05": True,
            "stars": "***",
            "better_model": "model_a" if mean_diff < 0 else "model_b",
        }

    se = math.sqrt(lrv / n)
    dm_raw = mean_diff / se

    if hln_correction:
        h = max(1, int(horizon))
        hln_sq = (n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n) / n
        dm_stat = dm_raw * math.sqrt(max(hln_sq, 1e-12))
        p_val = float(2.0 * stats.t.sf(abs(dm_stat), df=n - 1))
    else:
        dm_stat = dm_raw
        p_val = float(2.0 * stats.norm.sf(abs(dm_stat)))

    if p_val < 0.001:
        stars = "***"
    elif p_val < 0.01:
        stars = "**"
    elif p_val < 0.05:
        stars = "*"
    else:
        stars = ""

    better = "model_a" if dm_stat < 0 else ("model_b" if dm_stat > 0 else "tie")
    return {
        "n": int(n),
        "mean_loss_a": round(float(np.mean(la)), 6),
        "mean_loss_b": round(float(np.mean(lb)), 6),
        "mean_diff_a_minus_b": round(mean_diff, 6),
        "dm_stat": round(float(dm_stat), 4),
        "p_value": float(p_val),
        "significant_0_05": bool(p_val < 0.05),
        "stars": stars,
        "better_model": better,
    }


def diebold_mariano_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    loss: str = "ae",
    horizon: int = 1,
    max_lag: int | None = None,
    hln_correction: bool = True,
) -> dict[str, Any]:
    """Run Diebold-Mariano test comparing point forecasts pred_a vs. pred_b against y_true."""
    y = np.asarray(y_true, dtype=np.float64)
    ea = y - np.asarray(pred_a, dtype=np.float64)
    eb = y - np.asarray(pred_b, dtype=np.float64)

    loss_type = loss.lower()
    if loss_type == "ae":
        la, lb = np.abs(ea), np.abs(eb)
    elif loss_type == "se":
        la, lb = ea ** 2, eb ** 2
    else:
        raise ValueError(f"Unsupported loss type '{loss}'. Choose 'ae' or 'se'.")

    res = diebold_mariano_from_losses(
        la, lb, horizon=horizon, max_lag=max_lag, hln_correction=hln_correction
    )
    res["loss_type"] = loss_type
    return res


def per_obs_winkler_loss(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> np.ndarray:
    """Compute per-observation Winkler interval score vector for DM interval testing."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)


def align_and_compare_dm(
    df_ref: pd.DataFrame,
    df_other: pd.DataFrame,
    pred_col: str = "pred_q50_gbp",
    target_col: str = "y_true_gbp",
    loss: str = "ae",
    horizon: int = 1,
) -> dict[str, Any]:
    """Align two prediction DataFrames by (snapshot_date, listing_id) and run DM test."""
    merged = df_ref[["snapshot_date", "listing_id", target_col, pred_col]].merge(
        df_other[["snapshot_date", "listing_id", pred_col]],
        on=["snapshot_date", "listing_id"],
        suffixes=("_ref", "_other"),
        how="inner",
    )
    return diebold_mariano_test(
        y_true=merged[target_col].to_numpy(),
        pred_a=merged[f"{pred_col}_ref"].to_numpy(),
        pred_b=merged[f"{pred_col}_other"].to_numpy(),
        loss=loss,
        horizon=horizon,
    )
