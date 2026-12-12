"""Point and probabilistic interval forecasting evaluation metrics for DynComp-GNN.

Implements:
  - Point accuracy metrics: WAPE, MAE, RMSE, Log-MAE, Log-RMSE, R^2
  - Quantile / probabilistic metrics: Pinball Loss, Empirical Coverage, MPIW, Winkler Score
"""

from __future__ import annotations

from typing import Any

import numpy as np


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error: sum(|y - y_hat|) / sum(|y|)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    denom = float(np.sum(np.abs(y_t)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(np.abs(y_t - y_p)) / denom)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_t - y_p)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination (R^2)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    if ss_tot <= 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Mean pinball (quantile) loss for a single quantile q in (0, 1)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    diff = y_t - y_p
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def empirical_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Fraction of targets falling inside [lower, upper]."""
    y_t = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    return float(np.mean((y_t >= lo) & (y_t <= hi)))


def mpiw(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean Prediction Interval Width."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    return float(np.mean(hi - lo))


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Mean Winkler Interval Score at nominal miscoverage rate alpha (lower is better)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y_t = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    width = hi - lo
    below_pen = (2.0 / alpha) * np.maximum(lo - y_t, 0.0)
    above_pen = (2.0 / alpha) * np.maximum(y_t - hi, 0.0)
    return float(np.mean(width + below_pen + above_pen))


def evaluate_predictions(
    y_true_gbp: np.ndarray,
    pred_q50_gbp: np.ndarray,
    pred_q05_gbp: np.ndarray | None = None,
    pred_q95_gbp: np.ndarray | None = None,
    alpha: float = 0.10,
    prefix: str = "",
) -> dict[str, float]:
    """Compute full suite of GBP + log-price point and optional interval metrics."""
    y_t = np.asarray(y_true_gbp, dtype=np.float64)
    y_p = np.clip(np.asarray(pred_q50_gbp, dtype=np.float64), 0.0, None)
    y_t_log = np.log1p(np.clip(y_t, 0.0, None))
    y_p_log = np.log1p(y_p)

    p = f"{prefix}_" if prefix else ""
    metrics: dict[str, float] = {
        f"{p}wape": round(wape(y_t, y_p), 6),
        f"{p}mae": round(mae(y_t, y_p), 4),
        f"{p}rmse": round(rmse(y_t, y_p), 4),
        f"{p}log_mae": round(mae(y_t_log, y_p_log), 6),
        f"{p}log_rmse": round(rmse(y_t_log, y_p_log), 6),
        f"{p}r2": round(r2_score_np(y_t, y_p), 6),
    }

    if pred_q05_gbp is not None and pred_q95_gbp is not None:
        lo = np.clip(np.asarray(pred_q05_gbp, dtype=np.float64), 0.0, None)
        hi = np.maximum(np.clip(np.asarray(pred_q95_gbp, dtype=np.float64), 0.0, None), lo)
        lo_log = np.log1p(lo)
        hi_log = np.log1p(hi)

        metrics[f"{p}coverage"] = round(empirical_coverage(y_t, lo, hi), 6)
        metrics[f"{p}mpiw"] = round(mpiw(lo, hi), 4)
        metrics[f"{p}winkler"] = round(winkler_score(y_t, lo, hi, alpha=alpha), 4)
        metrics[f"{p}pinball_mean_log"] = round(
            float(
                np.mean(
                    [
                        pinball_loss(y_t_log, lo_log, alpha / 2.0),
                        pinball_loss(y_t_log, y_p_log, 0.50),
                        pinball_loss(y_t_log, hi_log, 1.0 - alpha / 2.0),
                    ]
                )
            ),
            6,
        )

    return metrics


def metrics_summary_table(results: dict[str, dict[str, Any]]) -> str:
    """Format a compact console comparison table across models."""
    header = (
        f"{'Model':<22} | {'Val WAPE':>8} | {'InDom WAPE':>10} {'InDom MAE':>10} {'InDom RMSE':>10} | "
        f"{'ZeroS WAPE':>10} {'ZeroS MAE':>9} | {'Cov90':>6} {'Time':>6}"
    )
    lines = [header, "-" * len(header)]
    for name, res in results.items():
        m = res.get("metrics", {})
        val_w = m.get("val_wape", float("nan")) * 100
        id_w = m.get("test_in_domain_wape", float("nan")) * 100
        id_mae = m.get("test_in_domain_mae", float("nan"))
        id_rmse = m.get("test_in_domain_rmse", float("nan"))
        zs_w = m.get("test_zero_shot_wape", float("nan")) * 100
        zs_mae = m.get("test_zero_shot_mae", float("nan"))
        cov = m.get("test_in_domain_coverage", float("nan"))
        cov_str = f"{cov * 100:5.1f}%" if np.isfinite(cov) else "   N/A"
        elapsed = res.get("elapsed_sec", 0.0)
        lines.append(
            f"{name:<22} | {val_w:>7.2f}% | {id_w:>9.2f}% {id_mae:>10.2f} {id_rmse:>10.2f} | "
            f"{zs_w:>9.2f}% {zs_mae:>9.2f} | {cov_str:>6} {elapsed:>5.1f}s"
        )
    return "\n".join(lines)
