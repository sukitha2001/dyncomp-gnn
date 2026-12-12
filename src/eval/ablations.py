"""Phase 6B: 4-RQ Evaluation Suite, 6-Variant Ablation Runner, LaTeX Tables & Paper Figures.

Covers all 4 Research Questions with reproducible MLflow-tracked artifacts:
  - RQ1 (Predictive Accuracy): Baseline ladder vs. DynComp-GNN + Diebold-Mariano tests
  - RQ2 (Zero-Shot Spatial Generalization): Held-out Camden & Richmond upon Thames tables
  - RQ3 (Regime & Shock Robustness): High-demand, sentiment-shock & extreme-tail breakdowns
  - RQ4 (Calibrated Uncertainty): Raw vs. Static CQR vs. Online ACI + Winkler DM tests
  - 6-Variant Ablation Study:
      (1) GRU only (no graph)
      (2) Static geographic graph (GATv2, geo_kernel only)
      (3) Geographic + structural graph (GATv2 + GRU, no RDSS)
      (4) Symmetric DCA + RDSS graph (GATv2 + GRU, no signed gaps)
      (5) Full Asymmetric Dynamic DCA + RDSS graph (DynComp-GNN)
      (6) Raw Quantiles vs. Static CQR vs. CQR + ACI
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch

from src.eval.metrics import empirical_coverage, evaluate_predictions, mpiw, winkler_score
from src.eval.significance import (
    align_and_compare_dm,
    diebold_mariano_from_losses,
    diebold_mariano_test,
    per_obs_winkler_loss,
)
from src.models.conformal_aci import calibrate_model_predictions
from src.models.dyncomp_gnn import train_and_evaluate_dyncomp_gnn
from src.utils.io import configure_mlflow, load_yaml, read_parquet_df, set_global_seed


def _latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
        .replace("£", "\\pounds ")
    )


def export_table_csv_and_latex(
    df: pd.DataFrame,
    stem: str,
    tables_dir: Path,
    caption: str,
    label: str,
) -> tuple[Path, Path]:
    """Save a summary DataFrame as both CSV and clean booktabs LaTeX table."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / f"{stem}.csv"
    tex_path = tables_dir / f"{stem}.tex"
    df.to_csv(csv_path, index=False)

    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(_latex_escape(c) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append("--" if not np.isfinite(v) else f"{v:.4f}")
            else:
                vals.append(_latex_escape(str(v)))
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
            "",
        ]
    )
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, tex_path


def _ensure_ablation_models(
    pipeline_config_path: str | Path,
    model_config_path: str | Path,
    gold_dir: Path,
    silver_dir: Path,
    aci_cfg: dict[str, Any],
    epochs: int = 18,
    force: bool = False,
    skip_train: bool = False,
) -> dict[str, Path]:
    """Ensure all 5 architectural ablation models have prediction & conformal calibration files."""
    pred_dir = gold_dir / "predictions"
    conf_dir = gold_dir / "conformal"
    conf_dir.mkdir(parents=True, exist_ok=True)

    # Variants to run if missing (GRU, Static GATv2, and Full DynComp-GNN come from Phase 4)
    new_variants = [
        {
            "key": "ablation_geo_struct_gru",
            "edge_mode": "geo_struct",
            "use_gru": True,
            "path": pred_dir / "ablation_geo_struct_gru.parquet",
        },
        {
            "key": "ablation_dca_symmetric_gru",
            "edge_mode": "symmetric",
            "use_gru": True,
            "path": pred_dir / "ablation_dca_symmetric_gru.parquet",
        },
    ]

    for spec in new_variants:
        if (force or not spec["path"].exists()) and not skip_train:
            print(f"\n[Ablation] Training missing variant: {spec['key']} (edge_mode={spec['edge_mode']})...")
            train_and_evaluate_dyncomp_gnn(
                pipeline_config_path=pipeline_config_path,
                model_config_path=model_config_path,
                encoder_type="gatv2",
                edge_mode=spec["edge_mode"],
                use_gru=spec["use_gru"],
                run_name=spec["key"],
                epochs_override=epochs,
            )

    model_paths = {
        "gru_only": pred_dir / "baselines" / "gru.parquet",
        "static_geo_gatv2": pred_dir / "baseline_static_gatv2.parquet",
        "geo_struct_gru": pred_dir / "ablation_geo_struct_gru.parquet",
        "dca_symmetric_gru": pred_dir / "ablation_dca_symmetric_gru.parquet",
        "dyncomp_gnn_full": pred_dir / "dyncomp_gnn_gatv2_full.parquet",
    }

    # Ensure conformal calibration outputs exist for every available ablation variant
    cal_map = {
        "gru_only": ("gru", conf_dir / "gru_calibrated.parquet"),
        "static_geo_gatv2": ("baseline_static_gatv2", conf_dir / "baseline_static_gatv2_calibrated.parquet"),
        "geo_struct_gru": ("ablation_geo_struct_gru", conf_dir / "ablation_geo_struct_gru_calibrated.parquet"),
        "dca_symmetric_gru": ("ablation_dca_symmetric_gru", conf_dir / "ablation_dca_symmetric_gru_calibrated.parquet"),
        "dyncomp_gnn_full": ("dyncomp_gnn_gatv2_full", conf_dir / "dyncomp_gnn_gatv2_full_calibrated.parquet"),
    }
    alpha = float(aci_cfg.get("alpha", 0.10))
    eta = float(aci_cfg.get("eta", 0.01))
    alpha_min = float(aci_cfg.get("alpha_min", 0.005))
    alpha_max = float(aci_cfg.get("alpha_max", 0.50))

    for key, p_path in model_paths.items():
        if not p_path.exists():
            continue
        conf_name, conf_path = cal_map[key]
        if force or not conf_path.exists():
            calibrate_model_predictions(
                model_name=conf_name,
                pred_path=p_path,
                silver_panel_path=silver_dir / "listings_panel.parquet",
                out_dir=conf_dir,
                alpha=alpha,
                eta=eta,
                alpha_min=alpha_min,
                alpha_max=alpha_max,
            )

    return model_paths


def _build_rq1_table(gold_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """RQ1: Predictive Accuracy + Diebold-Mariano significance tests on Val and Test In-Domain."""
    pred_dir = gold_dir / "predictions"
    models_order = [
        ("Naive Last-Price", pred_dir / "baselines" / "naive_last_price.parquet"),
        ("Naive Rolling Anchor", pred_dir / "baselines" / "naive_rolling_mean.parquet"),
        ("Ridge (Spatial)", pred_dir / "baselines" / "ridge.parquet"),
        ("LASSO (Spatial)", pred_dir / "baselines" / "lasso.parquet"),
        ("LightGBM (Spatial)", pred_dir / "baselines" / "lightgbm_spatial.parquet"),
        ("XGBoost (Spatial)", pred_dir / "baselines" / "xgboost_spatial.parquet"),
        ("LSTM (No Graph)", pred_dir / "baselines" / "lstm.parquet"),
        ("GRU (No Graph)", pred_dir / "baselines" / "gru.parquet"),
        ("Static GATv2 (Geo)", pred_dir / "baseline_static_gatv2.parquet"),
        ("DynComp-GNN (Full)", pred_dir / "dyncomp_gnn_gatv2_full.parquet"),
    ]
    loaded: dict[str, pd.DataFrame] = {
        label: read_parquet_df(p) for label, p in models_order if p.exists()
    }
    ref_df = loaded["DynComp-GNN (Full)"]
    ref_val = ref_df[ref_df["split_role"] == "val"]
    ref_test = ref_df[ref_df["split_role"] == "test_in_domain"]

    rows = []
    dm_details: dict[str, Any] = {}
    for label, df in loaded.items():
        va = df[df["split_role"] == "val"]
        te = df[df["split_role"] == "test_in_domain"]
        mv = evaluate_predictions(va["y_true_gbp"].to_numpy(), va["pred_q50_gbp"].to_numpy())
        mt = evaluate_predictions(te["y_true_gbp"].to_numpy(), te["pred_q50_gbp"].to_numpy())

        if label == "DynComp-GNN (Full)":
            dm_val_str, dm_test_str = "Ref", "Ref"
        else:
            dm_val = align_and_compare_dm(ref_val, va, loss="ae")
            dm_test = align_and_compare_dm(ref_test, te, loss="ae")
            dm_val_str = f"{dm_val['dm_stat']:+.2f}{dm_val['stars']}"
            dm_test_str = f"{dm_test['dm_stat']:+.2f}{dm_test['stars']}"
            dm_details[label] = {"val_dm_ae": dm_val, "test_in_domain_dm_ae": dm_test}

        rows.append(
            {
                "Model": label,
                "Val WAPE (%)": f"{mv['wape']*100:.2f}",
                "Val MAE (GBP)": f"{mv['mae']:.2f}",
                "DM vs DynComp (Val)": dm_val_str,
                "Test WAPE (%)": f"{mt['wape']*100:.2f}",
                "Test MAE (GBP)": f"{mt['mae']:.2f}",
                "Test RMSE (GBP)": f"{mt['rmse']:.2f}",
                "DM vs DynComp (Test)": dm_test_str,
            }
        )

    return pd.DataFrame(rows), dm_details


def _build_rq2_zeroshot_table(gold_dir: Path, alpha: float = 0.10) -> pd.DataFrame:
    """RQ2: Zero-Shot Held-Out Borough Generalization (Camden vs. Richmond upon Thames)."""
    conf_dir = gold_dir / "conformal"
    pred_dir = gold_dir / "predictions"
    splits_df = read_parquet_df(gold_dir / "split_assignments.parquet")
    borough_lookup = (
        splits_df[splits_df["split_role"] == "test_zero_shot"][["listing_id", "neighbourhood_cleansed"]]
        .drop_duplicates(subset=["listing_id"])
    )

    models = [
        ("Naive Last-Price", pred_dir / "baselines" / "naive_last_price.parquet", None),
        ("LightGBM (Spatial)", pred_dir / "baselines" / "lightgbm_spatial.parquet", conf_dir / "lightgbm_spatial_calibrated.parquet"),
        ("GRU (No Graph)", pred_dir / "baselines" / "gru.parquet", conf_dir / "gru_calibrated.parquet"),
        ("Static GATv2 (Geo)", pred_dir / "baseline_static_gatv2.parquet", conf_dir / "baseline_static_gatv2_calibrated.parquet"),
        ("DynComp-GNN (Full)", pred_dir / "dyncomp_gnn_gatv2_full.parquet", conf_dir / "dyncomp_gnn_gatv2_full_calibrated.parquet"),
    ]

    rows = []
    for label, p_path, c_path in models:
        if not p_path.exists():
            continue
        df = read_parquet_df(c_path if (c_path and c_path.exists()) else p_path)
        zs = df[df["split_role"] == "test_zero_shot"].merge(borough_lookup, on="listing_id", how="left")
        has_aci = "aci_q05_gbp" in zs.columns and "aci_q95_gbp" in zs.columns

        for scope_label, sub in [
            ("Camden (Central)", zs[zs["neighbourhood_cleansed"] == "Camden"]),
            ("Richmond upon Thames (Outer)", zs[zs["neighbourhood_cleansed"] == "Richmond upon Thames"]),
            ("All Zero-Shot", zs),
        ]:
            if len(sub) == 0:
                continue
            y = sub["y_true_gbp"].to_numpy()
            p50 = sub["pred_q50_gbp"].to_numpy()
            m = evaluate_predictions(
                y,
                p50,
                sub["aci_q05_gbp"].to_numpy() if has_aci else None,
                sub["aci_q95_gbp"].to_numpy() if has_aci else None,
                alpha=alpha,
            )
            rows.append(
                {
                    "Borough Scope": scope_label,
                    "Model": label,
                    "N": int(len(sub)),
                    "WAPE (%)": f"{m['wape']*100:.2f}",
                    "MAE (GBP)": f"{m['mae']:.2f}",
                    "RMSE (GBP)": f"{m['rmse']:.2f}",
                    "ACI Cov (%)": f"{m['coverage']*100:.2f}" if has_aci else "--",
                    "ACI Winkler": f"{m['winkler']:.2f}" if has_aci else "--",
                }
            )
    return pd.DataFrame(rows)


def _build_rq3_regime_table(gold_dir: Path, alpha: float = 0.10) -> tuple[pd.DataFrame, dict[str, Any]]:
    """RQ3: High-Demand, Sentiment-Shock & Extreme Price-Tail Regime Breakdown."""
    conf_dir = gold_dir / "conformal"
    features_df = read_parquet_df(
        gold_dir / "features.parquet",
        columns=[
            "snapshot_date",
            "listing_id",
            "cal_booking_pressure_30d",
            "rdss_score",
            "rdss_prior",
            "rdss_delta_lag1",
            "target_log_price_delta",
        ],
    )
    features_df["snapshot_date_str"] = pd.to_datetime(features_df["snapshot_date"]).dt.strftime("%Y-%m-%d")

    df_dyn = read_parquet_df(conf_dir / "dyncomp_gnn_gatv2_full_calibrated.parquet")
    df_sta = read_parquet_df(conf_dir / "baseline_static_gatv2_calibrated.parquet")

    te_dyn = df_dyn[df_dyn["split_role"] == "test_in_domain"].merge(
        features_df.drop(columns=["snapshot_date"]),
        left_on=["snapshot_date", "listing_id"],
        right_on=["snapshot_date_str", "listing_id"],
        how="left",
    )
    te_sta = df_sta[df_sta["split_role"] == "test_in_domain"]

    # Align both models identically by listing_id
    aligned = te_dyn.merge(
        te_sta[
            [
                "listing_id",
                "pred_q50_gbp",
                "aci_q05_gbp",
                "aci_q95_gbp",
            ]
        ],
        on="listing_id",
        suffixes=("_dyn", "_sta"),
        how="inner",
    )

    bp_q75 = float(aligned["cal_booking_pressure_30d"].quantile(0.75))
    sent_div = (aligned["rdss_score"] - aligned["rdss_prior"]).abs()
    sent_q75 = float(sent_div.quantile(0.75))
    jump_abs = aligned["target_log_price_delta"].abs()
    jump_q90 = float(jump_abs.quantile(0.90))

    regimes = [
        ("Normal Market", (aligned["cal_booking_pressure_30d"] < bp_q75) & (sent_div < sent_q75)),
        ("High-Demand (Top 25% Pressure)", aligned["cal_booking_pressure_30d"] >= bp_q75),
        ("Sentiment-Shock (Top 25% RDSS Shift)", sent_div >= sent_q75),
        ("Extreme Price-Tail (Top 10% Jump)", jump_abs >= jump_q90),
    ]

    rows = []
    dm_regime_stats: dict[str, Any] = {}
    for reg_name, mask in regimes:
        sub = aligned[mask]
        y = sub["y_true_gbp"].to_numpy()
        p_dyn = sub["pred_q50_gbp_dyn"].to_numpy()
        p_sta = sub["pred_q50_gbp_sta"].to_numpy()

        w_loss_dyn = per_obs_winkler_loss(
            y, sub["aci_q05_gbp_dyn"].to_numpy(), sub["aci_q95_gbp_dyn"].to_numpy(), alpha=alpha
        )
        w_loss_sta = per_obs_winkler_loss(
            y, sub["aci_q05_gbp_sta"].to_numpy(), sub["aci_q95_gbp_sta"].to_numpy(), alpha=alpha
        )
        dm_wink = diebold_mariano_from_losses(w_loss_dyn, w_loss_sta, horizon=1)
        dm_ae = diebold_mariano_test(y, p_dyn, p_sta, loss="ae", horizon=1)
        dm_regime_stats[reg_name] = {"dm_winkler_dyn_vs_static": dm_wink, "dm_ae_dyn_vs_static": dm_ae}

        for m_label, p50, lo, hi in [
            ("Static GATv2", p_sta, sub["aci_q05_gbp_sta"].to_numpy(), sub["aci_q95_gbp_sta"].to_numpy()),
            ("DynComp-GNN", p_dyn, sub["aci_q05_gbp_dyn"].to_numpy(), sub["aci_q95_gbp_dyn"].to_numpy()),
        ]:
            m = evaluate_predictions(y, p50, lo, hi, alpha=alpha)
            p90_err = float(np.quantile(np.abs(y - p50), 0.90))
            dm_col = (
                f"{dm_wink['dm_stat']:+.2f}{dm_wink['stars']}"
                if m_label == "DynComp-GNN"
                else "--"
            )
            rows.append(
                {
                    "Regime": reg_name,
                    "Model": m_label,
                    "N": int(len(sub)),
                    "WAPE (%)": f"{m['wape']*100:.2f}",
                    "MAE (GBP)": f"{m['mae']:.2f}",
                    "P90 Abs Err (GBP)": f"{p90_err:.2f}",
                    "ACI Cov (%)": f"{m['coverage']*100:.2f}",
                    "ACI Winkler": f"{m['winkler']:.2f}",
                    "DM Winkler (Dyn vs Sta)": dm_col,
                }
            )
    return pd.DataFrame(rows), dm_regime_stats


def _build_ablation_and_rq4_tables(
    gold_dir: Path,
    alpha: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build 6-variant architectural + calibration ablation table & RQ4 conformal DM table."""
    pred_dir = gold_dir / "predictions"
    conf_dir = gold_dir / "conformal"

    ablation_specs = [
        ("(1) GRU Only (No Graph)", pred_dir / "baselines" / "gru.parquet", conf_dir / "gru_calibrated.parquet"),
        ("(2) Static Geo Graph (No GRU)", pred_dir / "baseline_static_gatv2.parquet", conf_dir / "baseline_static_gatv2_calibrated.parquet"),
        ("(3) Geo + Struct Graph + GRU", pred_dir / "ablation_geo_struct_gru.parquet", conf_dir / "ablation_geo_struct_gru_calibrated.parquet"),
        ("(4) Symmetric DCA + RDSS + GRU", pred_dir / "ablation_dca_symmetric_gru.parquet", conf_dir / "ablation_dca_symmetric_gru_calibrated.parquet"),
        ("(5) Full Asymmetric DCA + RDSS + GRU", pred_dir / "dyncomp_gnn_gatv2_full.parquet", conf_dir / "dyncomp_gnn_gatv2_full_calibrated.parquet"),
    ]

    ablation_rows = []
    for label, p_path, c_path in ablation_specs:
        if not p_path.exists() or not c_path.exists():
            continue
        p_df = read_parquet_df(p_path)
        c_df = read_parquet_df(c_path)
        va = p_df[p_df["split_role"] == "val"]
        id_c = c_df[c_df["split_role"] == "test_in_domain"]
        zs_c = c_df[c_df["split_role"] == "test_zero_shot"]

        mv = evaluate_predictions(
            va["y_true_gbp"].to_numpy(),
            va["pred_q50_gbp"].to_numpy(),
            va["pred_q05_gbp"].to_numpy(),
            va["pred_q95_gbp"].to_numpy(),
            alpha=alpha,
        )
        m_id = evaluate_predictions(
            id_c["y_true_gbp"].to_numpy(),
            id_c["pred_q50_gbp"].to_numpy(),
            id_c["aci_q05_gbp"].to_numpy(),
            id_c["aci_q95_gbp"].to_numpy(),
            alpha=alpha,
        )
        m_zs = evaluate_predictions(
            zs_c["y_true_gbp"].to_numpy(),
            zs_c["pred_q50_gbp"].to_numpy(),
            zs_c["aci_q05_gbp"].to_numpy(),
            zs_c["aci_q95_gbp"].to_numpy(),
            alpha=alpha,
        )
        ablation_rows.append(
            {
                "Ablation Variant": label,
                "Val WAPE (%)": f"{mv['wape']*100:.2f}",
                "Val Pinball (Log)": f"{mv['pinball_mean_log']:.5f}",
                "InDom ACI Cov (%)": f"{m_id['coverage']*100:.2f}",
                "InDom ACI Winkler": f"{m_id['winkler']:.2f}",
                "ZeroShot ACI Cov (%)": f"{m_zs['coverage']*100:.2f}",
                "ZeroShot ACI Winkler": f"{m_zs['winkler']:.2f}",
            }
        )

    # (6) Uncertainty Calibration Ablation + DM Winkler significance test (Raw vs Static CQR vs CQR+ACI)
    dyn_cal = read_parquet_df(conf_dir / "dyncomp_gnn_gatv2_full_calibrated.parquet")
    rq4_rows = []
    rq4_dm: dict[str, Any] = {}
    for split_role, split_label in [("test_in_domain", "In-Domain (31 Boroughs)"), ("test_zero_shot", "Zero-Shot (Camden + Richmond)")]:
        sub = dyn_cal[dyn_cal["split_role"] == split_role]
        y = sub["y_true_gbp"].to_numpy()
        w_raw = per_obs_winkler_loss(y, sub["pred_q05_gbp"].to_numpy(), sub["pred_q95_gbp"].to_numpy(), alpha=alpha)
        w_cqr = per_obs_winkler_loss(y, sub["cqr_q05_gbp"].to_numpy(), sub["cqr_q95_gbp"].to_numpy(), alpha=alpha)
        w_aci = per_obs_winkler_loss(y, sub["aci_q05_gbp"].to_numpy(), sub["aci_q95_gbp"].to_numpy(), alpha=alpha)

        dm_aci_vs_raw = diebold_mariano_from_losses(w_aci, w_raw, horizon=1)
        dm_aci_vs_cqr = diebold_mariano_from_losses(w_aci, w_cqr, horizon=1)
        rq4_dm[split_role] = {
            "aci_vs_raw_winkler_dm": dm_aci_vs_raw,
            "aci_vs_cqr_winkler_dm": dm_aci_vs_cqr,
        }

        for m_name, lo, hi, dm_info in [
            ("(6a) Raw Uncalibrated Quantiles", sub["pred_q05_gbp"].to_numpy(), sub["pred_q95_gbp"].to_numpy(), dm_aci_vs_raw),
            ("(6b) Static CQR", sub["cqr_q05_gbp"].to_numpy(), sub["cqr_q95_gbp"].to_numpy(), dm_aci_vs_cqr),
            ("(6c) CQR + Online ACI (Ours)", sub["aci_q05_gbp"].to_numpy(), sub["aci_q95_gbp"].to_numpy(), None),
        ]:
            cov = empirical_coverage(y, lo, hi)
            width = mpiw(lo, hi)
            wink = winkler_score(y, lo, hi, alpha=alpha)
            gap = abs(cov - (1.0 - alpha)) * 100.0
            dm_str = "Ref" if dm_info is None else f"{dm_info['dm_stat']:+.2f}{dm_info['stars']}"
            rq4_rows.append(
                {
                    "Evaluation Split": split_label,
                    "Calibration Method": m_name,
                    "Coverage (%)": f"{cov*100:.2f}",
                    "Target Gap (%)": f"{gap:.2f}",
                    "MPIW (GBP)": f"{width:.2f}",
                    "Winkler Score": f"{wink:.2f}",
                    "DM Winkler (ACI vs Method)": dm_str,
                }
            )

    return pd.DataFrame(ablation_rows), pd.DataFrame(rq4_rows), rq4_dm


def _generate_figures(
    gold_dir: Path,
    figures_dir: Path,
    ablation_df: pd.DataFrame,
    rq2_df: pd.DataFrame,
    rq3_df: pd.DataFrame,
) -> list[Path]:
    """Generate 4 publication-ready 300-DPI matplotlib figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    saved: list[Path] = []
    conf_dir = gold_dir / "conformal"

    # --- Figure 1: ACI Coverage Over Time & Online alpha_t Adaptation ---
    traj = read_parquet_df(conf_dir / "dyncomp_gnn_gatv2_full_aci_trajectory.parquet")
    cal_df = read_parquet_df(conf_dir / "dyncomp_gnn_gatv2_full_calibrated.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    for ax, split_role, title in [
        (axes[0], "test_in_domain", "In-Domain Temporal Shift (31 Boroughs, n=42,432)"),
        (axes[1], "test_zero_shot", "Zero-Shot Spatial Transfer (Camden + Richmond, n=3,959)"),
    ]:
        t_sub = traj[traj["split_role"] == split_role].reset_index(drop=True)
        c_sub = cal_df[cal_df["split_role"] == split_role]
        raw_cov = empirical_coverage(
            c_sub["y_true_gbp"].to_numpy(),
            c_sub["pred_q05_gbp"].to_numpy(),
            c_sub["pred_q95_gbp"].to_numpy(),
        )
        cqr_cov = empirical_coverage(
            c_sub["y_true_gbp"].to_numpy(),
            c_sub["cqr_q05_gbp"].to_numpy(),
            c_sub["cqr_q95_gbp"].to_numpy(),
        )
        steps = t_sub["step"].to_numpy()
        roll_cov = t_sub["batch_coverage"].rolling(window=max(5, len(t_sub) // 15), min_periods=1).mean()

        ax.axhspan(88.0, 92.0, color="#2ca02c", alpha=0.12, label="Nominal 90% ± 2% Band")
        ax.axhline(90.0, color="#2ca02c", linestyle="--", linewidth=1.2)
        ax.axhline(raw_cov * 100.0, color="#d62728", linestyle=":", linewidth=1.5, label=f"Raw Quantiles ({raw_cov*100:.1f}%)")
        ax.axhline(cqr_cov * 100.0, color="#ff7f0e", linestyle="-.", linewidth=1.5, label=f"Static CQR ({cqr_cov*100:.1f}%)")
        ax.plot(steps, t_sub["cum_coverage"] * 100.0, color="#1f77b4", linewidth=2.2, label="CQR + ACI Cumulative")
        ax.plot(steps, roll_cov * 100.0, color="#1f77b4", alpha=0.35, linewidth=1.2, label="CQR + ACI Rolling")

        ax.set_title(title)
        ax.set_xlabel("Online Calibration Step (Chronological Stream)")
        ax.set_ylabel("Empirical Coverage (%)")
        ax.set_ylim(65.0, 96.0)
        ax.legend(loc="lower right", frameon=True)

    fig.suptitle("DynComp-GNN Uncertainty Calibration Under Seasonal & Spatial Shift (RQ4)", fontweight="bold")
    fig.tight_layout()
    f1 = figures_dir / "fig1_aci_coverage_over_time.png"
    fig.savefig(f1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(f1)

    # --- Figure 2: Architectural & Calibration Ablation Bar Charts ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    short_labels = [
        s.split(") ", 1)[-1].replace(" + GRU", "\n+GRU").replace(" (No Graph)", "\n(No Graph)").replace(" (No GRU)", "\n(No GRU)")
        for s in ablation_df["Ablation Variant"]
    ]
    x_pos = np.arange(len(short_labels))
    val_pinball = ablation_df["Val Pinball (Log)"].astype(float).to_numpy()
    id_wink = ablation_df["InDom ACI Winkler"].astype(float).to_numpy()
    zs_wink = ablation_df["ZeroShot ACI Winkler"].astype(float).to_numpy()

    colors = ["#7f7f7f", "#ff7f0e", "#9467bd", "#17becf", "#1f77b4"][: len(short_labels)]
    axes[0].bar(x_pos, val_pinball, color=colors, width=0.58, edgecolor="black", linewidth=0.6)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_labels, fontsize=8.5)
    axes[0].set_ylabel("Validation Multi-Quantile Pinball Loss (Log)")
    axes[0].set_title("(a) Validation Quantile Accuracy Across Ablations")
    axes[0].set_ylim(max(0.0, float(val_pinball.min()) - 0.002), float(val_pinball.max()) + 0.0015)

    w = 0.35
    axes[1].bar(x_pos - w / 2, id_wink, width=w, label="In-Domain Test", color="#1f77b4", edgecolor="black", linewidth=0.6)
    axes[1].bar(x_pos + w / 2, zs_wink, width=w, label="Zero-Shot Boroughs", color="#2ca02c", edgecolor="black", linewidth=0.6)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_labels, fontsize=8.5)
    axes[1].set_ylabel("ACI Winkler Score (Lower is Better)")
    axes[1].set_title("(b) Calibrated Interval Sharpness (In-Domain vs. Zero-Shot)")
    axes[1].legend(frameon=True)

    fig.suptitle("DynComp-GNN Component Ablation Study", fontweight="bold")
    fig.tight_layout()
    f2 = figures_dir / "fig2_ablation_comparison.png"
    fig.savefig(f2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(f2)

    # --- Figure 3: Dynamic DCA Edge Weight Rewiring & RQ3 Regime Tail-Error Breakdown ---
    graph_path = gold_dir / "graphs" / "graph_2026-06-19_indomain.pt"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    if graph_path.exists():
        g = torch.load(graph_path, weights_only=False)
        ea = g.edge_attr.numpy()
        geo_w = ea[:, 1]
        geo_struct_w = ea[:, 1] * ea[:, 2]
        dca_w = ea[:, 0]
        bins = np.linspace(0.0, 1.0, 41)
        axes[0].hist(geo_w, bins=bins, density=True, alpha=0.45, color="#ff7f0e", label=f"Static Geo Only (mean={geo_w.mean():.3f})")
        axes[0].hist(geo_struct_w, bins=bins, density=True, alpha=0.45, color="#9467bd", label=f"Geo × Structural (mean={geo_struct_w.mean():.3f})")
        axes[0].hist(dca_w, bins=bins, density=True, alpha=0.55, color="#1f77b4", label=f"Full DCA + RDSS (mean={dca_w.mean():.3f})")
        axes[0].set_title("(a) Competitive Graph Edge Weight Rewiring (London Jun 2026)")
        axes[0].set_xlabel("Edge Affinity Weight")
        axes[0].set_ylabel("Density")
        axes[0].legend(frameon=True)

    reg_names = list(dict.fromkeys(rq3_df["Regime"].tolist()))
    rx = np.arange(len(reg_names))
    dyn_w = [float(rq3_df[(rq3_df["Regime"] == r) & (rq3_df["Model"] == "DynComp-GNN")]["ACI Winkler"].iloc[0]) for r in reg_names]
    sta_w = [float(rq3_df[(rq3_df["Regime"] == r) & (rq3_df["Model"] == "Static GATv2")]["ACI Winkler"].iloc[0]) for r in reg_names]
    axes[1].bar(rx - 0.18, sta_w, width=0.35, color="#ff7f0e", edgecolor="black", linewidth=0.6, label="Static GATv2 + ACI")
    axes[1].bar(rx + 0.18, dyn_w, width=0.35, color="#1f77b4", edgecolor="black", linewidth=0.6, label="DynComp-GNN + ACI")
    axes[1].set_xticks(rx)
    axes[1].set_xticklabels([r.replace(" (", "\n(") for r in reg_names], fontsize=8.5)
    axes[1].set_ylabel("ACI Winkler Score (Lower is Better)")
    axes[1].set_title("(b) Regime & Shock Robustness Breakdown (RQ3)")
    axes[1].legend(frameon=True)

    fig.suptitle("Dynamic Competition Rewiring & Market Shock Performance", fontweight="bold")
    fig.tight_layout()
    f3 = figures_dir / "fig3_dca_rewiring_and_regimes.png"
    fig.savefig(f3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(f3)

    # --- Figure 4: Zero-Shot Borough Transfer (Camden vs. Richmond upon Thames) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=300)
    sub_models = ["LightGBM (Spatial)", "GRU (No Graph)", "Static GATv2 (Geo)", "DynComp-GNN (Full)"]
    mx = np.arange(len(sub_models))

    for ax, metric_col, ylabel, title in [
        (axes[0], "MAE (GBP)", "MAE (£ / night)", "(a) Zero-Shot Point MAE by Borough"),
        (axes[1], "ACI Winkler", "ACI Winkler Score (Lower is Better)", "(b) Zero-Shot Calibrated Interval Quality"),
    ]:
        cam_vals = [
            float(rq2_df[(rq2_df["Borough Scope"] == "Camden (Central)") & (rq2_df["Model"] == m)][metric_col].iloc[0])
            for m in sub_models
        ]
        ric_vals = [
            float(rq2_df[(rq2_df["Borough Scope"] == "Richmond upon Thames (Outer)") & (rq2_df["Model"] == m)][metric_col].iloc[0])
            for m in sub_models
        ]
        ax.bar(mx - 0.18, cam_vals, width=0.35, color="#1f77b4", edgecolor="black", linewidth=0.6, label="Camden (Central)")
        ax.bar(mx + 0.18, ric_vals, width=0.35, color="#2ca02c", edgecolor="black", linewidth=0.6, label="Richmond upon Thames (Outer)")
        ax.set_xticks(mx)
        ax.set_xticklabels([m.replace(" (", "\n(") for m in sub_models], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=True)

    fig.suptitle("Zero-Shot Inductive Generalization to Unseen London Boroughs (RQ2)", fontweight="bold")
    fig.tight_layout()
    f4 = figures_dir / "fig4_zeroshot_borough_transfer.png"
    fig.savefig(f4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(f4)

    return saved


def run_phase6_evaluation(
    pipeline_config_path: str | Path,
    model_config_path: str | Path,
    epochs: int = 18,
    force: bool = False,
    skip_train: bool = False,
) -> dict[str, Any]:
    """Run full Phase 6 4-RQ evaluation, 6-variant ablations, DM tests, LaTeX tables & figures."""
    t0 = time.perf_counter()
    pipeline_cfg = load_yaml(pipeline_config_path)
    model_cfg = load_yaml(model_config_path)
    seed = set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    paths_cfg = pipeline_cfg.get("paths", {})
    silver_dir = Path(paths_cfg.get("silver_dir", "data/silver"))
    gold_dir = Path(paths_cfg.get("gold_dir", "data/gold"))
    reports_dir = Path("reports")
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    aci_cfg = model_cfg.get("conformal_aci", {})
    alpha = float(aci_cfg.get("alpha", 0.10))

    print("=== Phase 6: 4-RQ Evaluation Suite, Ablations & Paper Artifacts ===")
    _ensure_ablation_models(
        pipeline_config_path=pipeline_config_path,
        model_config_path=model_config_path,
        gold_dir=gold_dir,
        silver_dir=silver_dir,
        aci_cfg=aci_cfg,
        epochs=epochs,
        force=force,
        skip_train=skip_train,
    )

    rq1_df, rq1_dm = _build_rq1_table(gold_dir)
    rq2_df = _build_rq2_zeroshot_table(gold_dir, alpha=alpha)
    rq3_df, rq3_dm = _build_rq3_regime_table(gold_dir, alpha=alpha)
    ablation_df, rq4_df, rq4_dm = _build_ablation_and_rq4_tables(gold_dir, alpha=alpha)

    exported_tables = []
    for df_tbl, stem, caption, label in [
        (rq1_df, "rq1_accuracy", "RQ1: Predictive Accuracy and Diebold-Mariano Tests Across Baselines and DynComp-GNN.", "tab:rq1_accuracy"),
        (rq2_df, "rq2_zeroshot_boroughs", "RQ2: Zero-Shot Spatial Generalization on Unseen Held-Out London Boroughs.", "tab:rq2_zeroshot"),
        (rq3_df, "rq3_regime_shocks", "RQ3: Regime and Shock Tail-Error Robustness (Static GATv2 vs. DynComp-GNN).", "tab:rq3_regimes"),
        (rq4_df, "rq4_uncertainty_calibration", "RQ4: Uncertainty Calibration Comparison (Raw Quantiles vs. Static CQR vs. Online ACI).", "tab:rq4_conformal"),
        (ablation_df, "ablation_summary", "Architectural Component Ablation Study (GRU, Static Geo, Geo+Struct, Symmetric vs. Asymmetric DCA).", "tab:ablations"),
    ]:
        csv_p, tex_p = export_table_csv_and_latex(df_tbl, stem, tables_dir, caption, label)
        exported_tables.extend([str(csv_p), str(tex_p)])

    exported_figs = _generate_figures(gold_dir, figures_dir, ablation_df, rq2_df, rq3_df)

    # Print readable tables to stdout
    print("\n--- RQ1: Predictive Accuracy & Diebold-Mariano Significance ---")
    print(rq1_df.to_string(index=False))
    print("\n--- RQ2: Zero-Shot Held-Out Borough Generalization ---")
    print(rq2_df.to_string(index=False))
    print("\n--- RQ3: Regime & Shock Tail-Error Breakdown ---")
    print(rq3_df.to_string(index=False))
    print("\n--- RQ4: Uncertainty Calibration & Winkler DM Significance ---")
    print(rq4_df.to_string(index=False))
    print("\n--- 6-Variant Architectural Ablation Summary ---")
    print(ablation_df.to_string(index=False))

    # Log consolidated Phase 6 artifacts & significance results to MLflow
    configure_mlflow(pipeline_cfg)
    summary_payload = {
        "layer": "phase6_4rq_evaluation",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "exported_tables": exported_tables,
        "exported_figures": [str(p) for p in exported_figs],
        "significance": {
            "rq1_dm": rq1_dm,
            "rq3_regime_dm": rq3_dm,
            "rq4_winkler_dm": rq4_dm,
        },
    }
    summary_path = reports_dir / "phase6_evaluation_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    with mlflow.start_run(run_name="phase6_4rq_evaluation_and_ablations") as run:
        mlflow.log_params({"phase": "phase6_eval", "alpha": alpha, "ablation_epochs": epochs, "seed": seed})
        mlflow.log_metrics(
            {
                "rq4_indomain_aci_vs_raw_dm_stat": rq4_dm["test_in_domain"]["aci_vs_raw_winkler_dm"]["dm_stat"],
                "rq4_indomain_aci_vs_raw_p_val": rq4_dm["test_in_domain"]["aci_vs_raw_winkler_dm"]["p_value"],
                "rq4_zeroshot_aci_vs_raw_dm_stat": rq4_dm["test_zero_shot"]["aci_vs_raw_winkler_dm"]["dm_stat"],
                "rq4_zeroshot_aci_vs_raw_p_val": rq4_dm["test_zero_shot"]["aci_vs_raw_winkler_dm"]["p_value"],
                "num_exported_tables": float(len(exported_tables)),
                "num_exported_figures": float(len(exported_figs)),
            }
        )
        mlflow.log_artifact(str(summary_path))
        for p in exported_tables:
            mlflow.log_artifact(p, artifact_path="tables")
        for p in exported_figs:
            mlflow.log_artifact(str(p), artifact_path="figures")
        summary_payload["mlflow_run_id"] = run.info.run_id

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    print(
        f"\n[PASS] Phase 6 complete ({summary_payload['elapsed_sec']:.1f}s) | "
        f"MLflow run_id={summary_payload['mlflow_run_id']} | "
        f"{len(exported_tables)} table files + {len(exported_figs)} figures exported to {reports_dir}/."
    )
    return summary_payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 6: 4-RQ Evaluation Suite, Ablations, LaTeX Tables & Paper Figures"
    )
    parser.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--epochs", type=int, default=18, help="Max epochs for missing GNN ablation runs.")
    parser.add_argument("--force", action="store_true", help="Re-train ablation variants even if cached.")
    parser.add_argument("--skip-train", action="store_true", help="Skip training missing ablation variants.")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_phase6_evaluation(
        pipeline_config_path=args.pipeline_config,
        model_config_path=args.model_config,
        epochs=args.epochs,
        force=args.force,
        skip_train=args.skip_train,
    )


if __name__ == "__main__":
    main()
