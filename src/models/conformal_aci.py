"""Phase 5: Conformal Uncertainty Calibration — Static CQR & Online Adaptive Conformal Inference (ACI).

Implements:
  1. Conformalized Quantile Regression (CQR, Romano et al. 2019) in log-price space,
     producing multiplicative GBP intervals with distribution-free finite-sample guarantees.
  2. Adaptive Conformal Inference (ACI, Gibbs & Candes 2021) with strictly causal online
     miscoverage updates:
         alpha_{t+1} = clip(alpha_t + eta * (alpha - err_t), alpha_min, alpha_max)
     paired with a rolling causal nonconformity score window to adapt under seasonal
     and regime distribution shifts.
  3. Evaluation of Empirical Coverage, MPIW, and Winkler Score across Uncalibrated,
     Static CQR, and CQR + ACI on both in-domain and zero-shot hold-out boroughs,
     logged to MLflow.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd

from src.eval.metrics import evaluate_predictions
from src.utils.io import (
    configure_mlflow,
    load_yaml,
    read_parquet_df,
    set_global_seed,
    write_parquet_df,
)


def compute_cqr_scores(
    y_true_log: np.ndarray,
    q_low_log: np.ndarray,
    q_high_log: np.ndarray,
) -> np.ndarray:
    """Compute CQR nonconformity scores E_i = max(q_low - y, y - q_high)."""
    y = np.asarray(y_true_log, dtype=np.float64)
    lo = np.asarray(q_low_log, dtype=np.float64)
    hi = np.asarray(q_high_log, dtype=np.float64)
    return np.maximum(lo - y, y - hi)


def conformal_quantile(scores: np.ndarray, alpha_t: float) -> float:
    """Compute the finite-sample (1 - alpha_t) conformal quantile of calibration scores."""
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0
    if alpha_t <= 0.0:
        return float(np.max(arr))
    if alpha_t >= 1.0:
        return float(np.min(arr))
    level = min(1.0, math.ceil((1.0 - alpha_t) * (n + 1)) / n)
    return float(np.quantile(arr, level, method="higher"))


def apply_cqr_margin(
    q_low_log: np.ndarray,
    q_high_log: np.ndarray,
    q_margin: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply conformal margin in log-price space and map back to GBP."""
    lo_log = np.asarray(q_low_log, dtype=np.float64) - q_margin
    hi_log = np.asarray(q_high_log, dtype=np.float64) + q_margin
    # Ensure non-degenerate ordering [lo <= hi] and safe bounds for expm1
    mid = 0.5 * (lo_log + hi_log)
    crossed = lo_log > hi_log
    if np.any(crossed):
        lo_log = np.where(crossed, mid, lo_log)
        hi_log = np.where(crossed, mid, hi_log)

    lo_log_c = np.clip(lo_log, 0.0, 10.0)
    hi_log_c = np.clip(hi_log, 0.0, 10.0)
    lo_gbp = np.expm1(lo_log_c)
    hi_gbp = np.expm1(hi_log_c)
    return lo_log_c, hi_log_c, lo_gbp, hi_gbp


def run_static_cqr(
    cal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    alpha: float = 0.10,
) -> tuple[pd.DataFrame, float]:
    """Fit static CQR margin on cal_df and apply to eval_df."""
    cal_scores = compute_cqr_scores(
        cal_df["y_true_log"].to_numpy(),
        cal_df["pred_q05_log"].to_numpy(),
        cal_df["pred_q95_log"].to_numpy(),
    )
    q_hat = conformal_quantile(cal_scores, alpha)
    lo_l, hi_l, lo_g, hi_g = apply_cqr_margin(
        eval_df["pred_q05_log"].to_numpy(),
        eval_df["pred_q95_log"].to_numpy(),
        q_hat,
    )
    out = eval_df.copy()
    out["cqr_q_margin_log"] = q_hat
    out["cqr_q05_log"] = lo_l
    out["cqr_q95_log"] = hi_l
    out["cqr_q05_gbp"] = lo_g
    out["cqr_q95_gbp"] = hi_g
    return out, q_hat


def run_online_aci(
    cal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    alpha: float = 0.10,
    eta: float = 0.01,
    alpha_min: float = 0.005,
    alpha_max: float = 0.50,
    step_batch_size: int = 100,
    window_size: int = 2000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run strictly causal online Adaptive Conformal Inference (ACI) over ordered test batches.

    At step t:
      1. Compute q_t from the causal score buffer (past scores only) at level (1 - alpha_t).
      2. Form calibrated intervals [q05 - q_t, q95 + q_t] for batch t.
      3. Observe realized miscoverage err_t on batch t.
      4. Update alpha_{t+1} = clip(alpha_t + eta * (alpha - err_t), alpha_min, alpha_max)
         and push realized batch t scores into the sliding causal buffer.
    """
    init_scores = compute_cqr_scores(
        cal_df["y_true_log"].to_numpy(),
        cal_df["pred_q05_log"].to_numpy(),
        cal_df["pred_q95_log"].to_numpy(),
    )
    # Initialize causal sliding buffer from calibration scores (up to window_size most recent)
    if len(init_scores) > window_size:
        init_scores = init_scores[-window_size:]
    score_buffer: deque[float] = deque(init_scores.tolist(), maxlen=window_size)

    y_log = eval_df["y_true_log"].to_numpy(dtype=np.float64)
    y_gbp = eval_df["y_true_gbp"].to_numpy(dtype=np.float64)
    q05_log = eval_df["pred_q05_log"].to_numpy(dtype=np.float64)
    q95_log = eval_df["pred_q95_log"].to_numpy(dtype=np.float64)

    n = len(eval_df)
    aci_alpha_arr = np.empty(n, dtype=np.float64)
    aci_q_margin_arr = np.empty(n, dtype=np.float64)
    aci_lo_log = np.empty(n, dtype=np.float64)
    aci_hi_log = np.empty(n, dtype=np.float64)
    aci_lo_gbp = np.empty(n, dtype=np.float64)
    aci_hi_gbp = np.empty(n, dtype=np.float64)

    alpha_t = float(alpha)
    cum_covered = 0
    cum_seen = 0
    traj_rows: list[dict[str, Any]] = []

    bs = max(1, int(step_batch_size))
    for step_idx, start in enumerate(range(0, n, bs)):
        end = min(start + bs, n)
        # 1. Causal conformal margin using ONLY scores strictly prior to step_idx
        buf_arr = np.fromiter(score_buffer, dtype=np.float64, count=len(score_buffer))
        q_t = conformal_quantile(buf_arr, alpha_t)

        # 2. Issue calibrated intervals for batch t
        lo_l, hi_l, lo_g, hi_g = apply_cqr_margin(q05_log[start:end], q95_log[start:end], q_t)
        aci_alpha_arr[start:end] = alpha_t
        aci_q_margin_arr[start:end] = q_t
        aci_lo_log[start:end] = lo_l
        aci_hi_log[start:end] = hi_l
        aci_lo_gbp[start:end] = lo_g
        aci_hi_gbp[start:end] = hi_g

        # 3. Observe realized coverage on batch t
        covered = (y_gbp[start:end] >= lo_g) & (y_gbp[start:end] <= hi_g)
        batch_cov = float(np.mean(covered))
        err_t = 1.0 - batch_cov
        cum_covered += int(np.sum(covered))
        cum_seen += int(end - start)

        traj_rows.append(
            {
                "step": step_idx,
                "n_batch": int(end - start),
                "cum_seen": cum_seen,
                "alpha_t": round(alpha_t, 6),
                "q_margin_log": round(q_t, 6),
                "batch_coverage": round(batch_cov, 6),
                "batch_miscoverage": round(err_t, 6),
                "cum_coverage": round(cum_covered / cum_seen, 6),
                "batch_mpiw_gbp": round(float(np.mean(hi_g - lo_g)), 4),
            }
        )

        # 4. Online ACI update + causal buffer append
        alpha_t = float(np.clip(alpha_t + eta * (alpha - err_t), alpha_min, alpha_max))
        batch_scores = compute_cqr_scores(y_log[start:end], q05_log[start:end], q95_log[start:end])
        score_buffer.extend(batch_scores.tolist())

    out = eval_df.copy()
    out["aci_alpha_t"] = aci_alpha_arr
    out["aci_q_margin_log"] = aci_q_margin_arr
    out["aci_q05_log"] = aci_lo_log
    out["aci_q95_log"] = aci_hi_log
    out["aci_q05_gbp"] = aci_lo_gbp
    out["aci_q95_gbp"] = aci_hi_gbp

    traj_df = pd.DataFrame(traj_rows)
    return out, traj_df


def _order_test_stream_chronologically(
    eval_df: pd.DataFrame,
    silver_panel_path: Path,
) -> pd.DataFrame:
    """Order test listings chronologically by target scrape date (with deterministic listing_id tiebreak)."""
    df = eval_df.copy()
    if silver_panel_path.exists():
        panel = read_parquet_df(
            silver_panel_path, columns=["snapshot_date", "listing_id", "last_scraped"]
        )
        panel["snapshot_date_str"] = pd.to_datetime(panel["snapshot_date"]).dt.strftime("%Y-%m-%d")
        # Target snapshot is the next snapshot after eval_df's snapshot_date
        all_dates = sorted(panel["snapshot_date_str"].unique().tolist())
        snap_str = str(df["snapshot_date"].iloc[0])
        if snap_str in all_dates and all_dates.index(snap_str) + 1 < len(all_dates):
            target_snap = all_dates[all_dates.index(snap_str) + 1]
            t_meta = (
                panel.loc[
                    panel["snapshot_date_str"] == target_snap, ["listing_id", "last_scraped"]
                ]
                .drop_duplicates(subset=["listing_id"])
                .rename(columns={"last_scraped": "_target_scraped"})
            )
            df = df.merge(t_meta, on="listing_id", how="left")
            df = df.sort_values(["_target_scraped", "listing_id"], kind="mergesort").drop(
                columns=["_target_scraped"]
            )
            return df.reset_index(drop=True)

    return df.sort_values(["snapshot_date", "listing_id"], kind="mergesort").reset_index(drop=True)


def calibrate_model_predictions(
    model_name: str,
    pred_path: Path,
    silver_panel_path: Path,
    out_dir: Path,
    alpha: float = 0.10,
    eta: float = 0.01,
    alpha_min: float = 0.005,
    alpha_max: float = 0.50,
    step_batch_size: int = 100,
    window_size: int = 2000,
) -> dict[str, Any]:
    """Run Uncalibrated vs Static CQR vs CQR+ACI on one quantile model's predictions."""
    df = read_parquet_df(pred_path)
    required = {"pred_q05_log", "pred_q50_log", "pred_q95_log", "y_true_log", "y_true_gbp"}
    if not required.issubset(df.columns):
        raise ValueError(f"{pred_path} does not contain quantile prediction columns.")

    cal_df = df[df["split_role"] == "val"].copy().reset_index(drop=True)
    if len(cal_df) == 0:
        raise ValueError(f"No calibration ('val') rows found in {pred_path}.")

    model_summary: dict[str, Any] = {
        "model": model_name,
        "predictions_path": str(pred_path),
        "n_cal": int(len(cal_df)),
        "alpha": alpha,
        "nominal_coverage": round(1.0 - alpha, 4),
        "eta": eta,
        "splits": {},
    }

    calibrated_frames: list[pd.DataFrame] = []
    traj_frames: list[pd.DataFrame] = []

    for split_role in ("test_in_domain", "test_zero_shot"):
        sub = df[df["split_role"] == split_role].copy()
        if len(sub) == 0:
            continue
        sub = _order_test_stream_chronologically(sub, silver_panel_path=silver_panel_path)

        # Use smaller step batch size on the ~4k zero-shot split so ACI has ~80 online updates
        eff_bs = step_batch_size if len(sub) >= 10000 else min(50, step_batch_size)
        eff_win = window_size if len(sub) >= 10000 else min(500, window_size)

        cqr_df, static_q_hat = run_static_cqr(cal_df, sub, alpha=alpha)
        aci_df, traj_df = run_online_aci(
            cal_df=cal_df,
            eval_df=cqr_df,
            alpha=alpha,
            eta=eta,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            step_batch_size=eff_bs,
            window_size=eff_win,
        )
        traj_df["split_role"] = split_role
        traj_df["model"] = model_name
        calibrated_frames.append(aci_df)
        traj_frames.append(traj_df)

        y_gbp = aci_df["y_true_gbp"].to_numpy()
        q50_gbp = aci_df["pred_q50_gbp"].to_numpy()

        raw_m = evaluate_predictions(
            y_gbp, q50_gbp, aci_df["pred_q05_gbp"].to_numpy(), aci_df["pred_q95_gbp"].to_numpy(), alpha=alpha
        )
        cqr_m = evaluate_predictions(
            y_gbp, q50_gbp, aci_df["cqr_q05_gbp"].to_numpy(), aci_df["cqr_q95_gbp"].to_numpy(), alpha=alpha
        )
        aci_m = evaluate_predictions(
            y_gbp, q50_gbp, aci_df["aci_q05_gbp"].to_numpy(), aci_df["aci_q95_gbp"].to_numpy(), alpha=alpha
        )

        # Also evaluate post-warmup ACI coverage (excluding initial 10% adaptation steps)
        warm = max(1, int(0.10 * len(aci_df)))
        aci_post_warm_cov = float(
            np.mean(
                (y_gbp[warm:] >= aci_df["aci_q05_gbp"].to_numpy()[warm:])
                & (y_gbp[warm:] <= aci_df["aci_q95_gbp"].to_numpy()[warm:])
            )
        )

        model_summary["splits"][split_role] = {
            "n_eval": int(len(aci_df)),
            "static_cqr_q_margin_log": round(static_q_hat, 6),
            "aci_final_alpha_t": round(float(aci_df["aci_alpha_t"].iloc[-1]), 6),
            "aci_post_warmup_coverage": round(aci_post_warm_cov, 6),
            "uncalibrated": {
                "coverage": raw_m["coverage"],
                "mpiw": raw_m["mpiw"],
                "winkler": raw_m["winkler"],
            },
            "static_cqr": {
                "coverage": cqr_m["coverage"],
                "mpiw": cqr_m["mpiw"],
                "winkler": cqr_m["winkler"],
            },
            "cqr_aci": {
                "coverage": aci_m["coverage"],
                "mpiw": aci_m["mpiw"],
                "winkler": aci_m["winkler"],
                "coverage_gap_from_nominal": round(abs(aci_m["coverage"] - (1.0 - alpha)), 6),
            },
        }

    cal_all = pd.concat(calibrated_frames, ignore_index=True)
    traj_all = pd.concat(traj_frames, ignore_index=True)
    cal_path = write_parquet_df(cal_all, out_dir / f"{model_name}_calibrated.parquet")
    traj_path = write_parquet_df(traj_all, out_dir / f"{model_name}_aci_trajectory.parquet")
    model_summary["calibrated_path"] = str(cal_path)
    model_summary["trajectory_path"] = str(traj_path)
    return model_summary


def run_conformal_calibration(
    pipeline_config_path: str | Path,
    model_config_path: str | Path,
) -> dict[str, Any]:
    """Calibrate all Phase 4 quantile models via Static CQR and CQR + ACI and log to MLflow."""
    t0 = time.perf_counter()
    pipeline_cfg = load_yaml(pipeline_config_path)
    model_cfg = load_yaml(model_config_path)
    seed = set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    paths_cfg = pipeline_cfg.get("paths", {})
    silver_dir = Path(paths_cfg.get("silver_dir", "data/silver"))
    gold_dir = Path(paths_cfg.get("gold_dir", "data/gold"))
    pred_dir = gold_dir / "predictions"
    out_dir = gold_dir / "conformal"
    out_dir.mkdir(parents=True, exist_ok=True)

    aci_cfg = model_cfg.get("conformal_aci", {})
    alpha = float(aci_cfg.get("alpha", 0.10))
    eta = float(aci_cfg.get("eta", 0.01))
    alpha_min = float(aci_cfg.get("alpha_min", 0.005))
    alpha_max = float(aci_cfg.get("alpha_max", 0.50))
    step_batch_size = int(aci_cfg.get("step_batch_size", 100))
    window_size = int(aci_cfg.get("window_size", 2000))

    # Candidate quantile prediction files produced in Phase 4
    candidates: list[tuple[str, Path]] = [
        ("dyncomp_gnn_gatv2_full", pred_dir / "dyncomp_gnn_gatv2_full.parquet"),
        ("baseline_static_gatv2", pred_dir / "baseline_static_gatv2.parquet"),
        ("lightgbm_spatial", pred_dir / "baselines" / "lightgbm_spatial.parquet"),
        ("gru", pred_dir / "baselines" / "gru.parquet"),
        ("lstm", pred_dir / "baselines" / "lstm.parquet"),
    ]
    available = [(name, p) for name, p in candidates if p.exists()]
    if not available:
        raise FileNotFoundError(
            f"No Phase 4 quantile prediction Parquet files found in {pred_dir}/."
        )

    configure_mlflow(pipeline_cfg)
    print(
        f"=== Phase 5: Conformal Uncertainty Calibration (CQR + ACI) "
        f"[target={(1 - alpha)*100:.0f}%, eta={eta}, window={window_size}] ==="
    )

    all_summaries: dict[str, Any] = {}

    for model_name, pred_path in available:
        summary = calibrate_model_predictions(
            model_name=model_name,
            pred_path=pred_path,
            silver_panel_path=silver_dir / "listings_panel.parquet",
            out_dir=out_dir,
            alpha=alpha,
            eta=eta,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            step_batch_size=step_batch_size,
            window_size=window_size,
        )

        with mlflow.start_run(run_name=f"conformal_aci_{model_name}") as run:
            mlflow.log_params(
                {
                    "phase": "phase5_conformal_aci",
                    "model_name": model_name,
                    "alpha": alpha,
                    "eta": eta,
                    "step_batch_size": step_batch_size,
                    "window_size": window_size,
                    "seed": seed,
                }
            )
            flat_metrics: dict[str, float] = {}
            for split_role, sp_res in summary["splits"].items():
                for method in ("uncalibrated", "static_cqr", "cqr_aci"):
                    for m_k in ("coverage", "mpiw", "winkler"):
                        flat_metrics[f"{split_role}_{method}_{m_k}"] = sp_res[method][m_k]
                flat_metrics[f"{split_role}_aci_post_warmup_cov"] = sp_res[
                    "aci_post_warmup_coverage"
                ]
            mlflow.log_metrics(flat_metrics)
            summary["mlflow_run_id"] = run.info.run_id

        all_summaries[model_name] = summary

    # Print crisp comparison table
    for split_role in ("test_in_domain", "test_zero_shot"):
        print(f"\n--- Conformal Calibration Results ({split_role}, Target = {(1-alpha)*100:.0f}%) ---")
        header = (
            f"{'Model':<23} | {'Raw Cov':>7} {'Raw Wink':>9} | "
            f"{'CQR Cov':>7} {'CQR Wink':>9} | "
            f"{'ACI Cov':>7} {'ACI MPIW':>9} {'ACI Wink':>9} {'Gap':>6}"
        )
        print(header)
        print("-" * len(header))
        for model_name, summ in all_summaries.items():
            sp = summ["splits"].get(split_role)
            if not sp:
                continue
            r, c, a = sp["uncalibrated"], sp["static_cqr"], sp["cqr_aci"]
            print(
                f"{model_name:<23} | {r['coverage']*100:>6.2f}% {r['winkler']:>9.2f} | "
                f"{c['coverage']*100:>6.2f}% {c['winkler']:>9.2f} | "
                f"{a['coverage']*100:>6.2f}% £{a['mpiw']:>8.2f} {a['winkler']:>9.2f} "
                f"{a['coverage_gap_from_nominal']*100:>5.2f}%"
            )

    report = {
        "layer": "phase5_conformal_aci",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "alpha": alpha,
        "nominal_coverage": round(1.0 - alpha, 4),
        "eta": eta,
        "models": all_summaries,
    }
    report_path = out_dir / "conformal_summary.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"\nSaved conformal calibration report to {report_path} ({report['elapsed_sec']:.1f}s).")
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 5: Conformalized Quantile Regression (CQR) + Adaptive Conformal Inference (ACI)"
    )
    parser.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_conformal_calibration(args.pipeline_config, args.model_config)


if __name__ == "__main__":
    main()
