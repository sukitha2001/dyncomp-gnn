"""Phase 2C: Spatial Autocorrelation Diagnostics (Global & Local Moran's I).

Computes Global Moran's I and Local Moran's I (LISA) on nightly prices across
Silver snapshots using memory-safe sparse k-NN spatial weights (libpysal + esda),
and logs all diagnostics to MLflow.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN

from src.utils.io import (
    configure_mlflow,
    load_yaml,
    read_parquet_df,
    set_global_seed,
    write_parquet_df,
)

LISA_QUADRANT_LABELS = {
    1: "HH",  # High-High (expensive cluster)
    2: "LH",  # Low-High (cheap outlier in expensive area)
    3: "LL",  # Low-Low (affordable cluster)
    4: "HL",  # High-Low (expensive outlier in affordable area)
}


def project_lonlat_to_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Equirectangular local tangent projection to kilometers (accurate across London)."""
    lat_rad = np.radians(lat.astype(np.float64))
    lon_rad = np.radians(lon.astype(np.float64))
    mean_lat = float(np.mean(lat_rad))
    earth_r_km = 6371.0088
    x_km = earth_r_km * lon_rad * np.cos(mean_lat)
    y_km = earth_r_km * lat_rad
    return np.column_stack([x_km, y_km])


def compute_morans_i_for_snapshot(
    df_snap: pd.DataFrame,
    k_neighbors: int = 15,
    permutations: int = 199,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute Global & Local Moran's I on log_price_gbp and price_gbp for one snapshot."""
    df = df_snap.dropna(subset=["latitude", "longitude", "price_gbp"]).copy().reset_index(drop=True)
    n = len(df)
    if n < k_neighbors + 2:
        raise ValueError(f"Not enough listings ({n}) to build k={k_neighbors} spatial weights.")

    coords_km = project_lonlat_to_km(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    # Add tiny deterministic jitter (1e-6 km ~ 1 mm) so co-located flats in the same building
    # never cause degenerate zero-distance k-NN ties.
    rng = np.random.default_rng(seed)
    coords_km = coords_km + rng.normal(0.0, 1e-6, size=coords_km.shape)

    w = KNN.from_array(coords_km, k=k_neighbors)
    w.transform = "r"

    y_log = np.log1p(df["price_gbp"].to_numpy(dtype=np.float64))
    y_raw = df["price_gbp"].to_numpy(dtype=np.float64)

    np.random.seed(seed)
    mi_log = Moran(y_log, w, permutations=permutations)
    np.random.seed(seed)
    mi_raw = Moran(y_raw, w, permutations=permutations)

    lisa = Moran_Local(y_log, w, permutations=permutations, seed=seed)
    sig_mask = lisa.p_sim < alpha
    cluster_labels = np.where(
        sig_mask,
        [LISA_QUADRANT_LABELS.get(int(q), "NS") for q in lisa.q],
        "NS",
    )

    lisa_df = pd.DataFrame(
        {
            "snapshot_date": df["snapshot_date"].values,
            "listing_id": df["listing_id"].astype(np.int64).values,
            "neighbourhood_cleansed": df["neighbourhood_cleansed"].values,
            "price_gbp": y_raw,
            "log_price_gbp": y_log,
            "lisa_I": lisa.Is.astype(np.float64),
            "lisa_p_sim": lisa.p_sim.astype(np.float64),
            "lisa_quadrant": lisa.q.astype(np.int8),
            "lisa_cluster": cluster_labels,
        }
    )

    cluster_counts = pd.Series(cluster_labels).value_counts().to_dict()
    summary = {
        "n_listings": int(n),
        "k_neighbors": int(k_neighbors),
        "permutations": int(permutations),
        "log_price": {
            "morans_I": round(float(mi_log.I), 6),
            "expected_I": round(float(mi_log.EI), 6),
            "z_sim": round(float(mi_log.z_sim), 4),
            "p_sim": round(float(mi_log.p_sim), 6),
            "significant_at_0_05": bool(mi_log.p_sim < alpha),
        },
        "raw_price": {
            "morans_I": round(float(mi_raw.I), 6),
            "expected_I": round(float(mi_raw.EI), 6),
            "z_sim": round(float(mi_raw.z_sim), 4),
            "p_sim": round(float(mi_raw.p_sim), 6),
            "significant_at_0_05": bool(mi_raw.p_sim < alpha),
        },
        "lisa_clusters": {
            lbl: int(cluster_counts.get(lbl, 0)) for lbl in ("HH", "LL", "HL", "LH", "NS")
        },
        "lisa_pct_significant": round(float(sig_mask.mean()) * 100.0, 2),
    }
    return summary, lisa_df


def run_spatial_diagnostics(
    pipeline_config_path: str | Path,
    model_config_path: str | Path,
    permutations: int = 199,
) -> dict[str, Any]:
    """Compute Global & Local Moran's I for every clean Silver snapshot and log to MLflow."""
    t0 = time.perf_counter()
    pipeline_cfg = load_yaml(pipeline_config_path)
    model_cfg = load_yaml(model_config_path)
    seed = set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    silver_dir = Path(pipeline_cfg.get("paths", {}).get("silver_dir", "data/silver"))
    k_neighbors = int(model_cfg.get("dca_graph", {}).get("k_neighbors", 15))

    panel_path = silver_dir / "listings_panel.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Silver listings panel not found at {panel_path}. Run src.silver.clean_panel first."
        )
    panel_df = read_parquet_df(panel_path)

    mlflow_meta = configure_mlflow(pipeline_cfg)
    print(
        f"=== Phase 2C: Global & Local Moran's I Diagnostics "
        f"(k={k_neighbors}, perms={permutations}) ==="
    )

    snapshot_dates = sorted(panel_df["snapshot_date"].astype(str).unique().tolist())
    results: dict[str, Any] = {}
    lisa_frames: list[pd.DataFrame] = []

    with mlflow.start_run(run_name="phase2_morans_i_diagnostics") as run:
        mlflow.log_params(
            {
                "phase": "phase2_silver",
                "k_neighbors": k_neighbors,
                "permutations": permutations,
                "seed": seed,
                "num_snapshots": len(snapshot_dates),
            }
        )

        for idx, snap_date in enumerate(snapshot_dates):
            t_snap = time.perf_counter()
            sub = panel_df[panel_df["snapshot_date"].astype(str) == snap_date]
            summary, lisa_df = compute_morans_i_for_snapshot(
                df_snap=sub,
                k_neighbors=k_neighbors,
                permutations=permutations,
                seed=seed,
            )
            results[snap_date] = summary
            lisa_frames.append(lisa_df)

            lp = summary["log_price"]
            rp = summary["raw_price"]
            cl = summary["lisa_clusters"]
            print(
                f"  - {snap_date} (n={summary['n_listings']:,}): "
                f"log-price Moran's I={lp['morans_I']:.4f} (z={lp['z_sim']:.2f}, p={lp['p_sim']:.4f}) | "
                f"raw-price I={rp['morans_I']:.4f} | "
                f"LISA sig={summary['lisa_pct_significant']:.1f}% "
                f"(HH={cl['HH']:,}, LL={cl['LL']:,}, HL={cl['HL']:,}, LH={cl['LH']:,}) "
                f"({time.perf_counter() - t_snap:.1f}s)"
            )

            mlflow.log_metrics(
                {
                    "morans_i_log_price": lp["morans_I"],
                    "morans_z_log_price": lp["z_sim"],
                    "morans_p_log_price": lp["p_sim"],
                    "morans_i_raw_price": rp["morans_I"],
                    "lisa_pct_significant": summary["lisa_pct_significant"],
                },
                step=idx,
            )

        mean_i_log = float(np.mean([r["log_price"]["morans_I"] for r in results.values()]))
        mean_i_raw = float(np.mean([r["raw_price"]["morans_I"] for r in results.values()]))
        mlflow.log_metrics(
            {
                "mean_morans_i_log_price": mean_i_log,
                "mean_morans_i_raw_price": mean_i_raw,
            }
        )

        lisa_all = pd.concat(lisa_frames, ignore_index=True)
        lisa_path = write_parquet_df(lisa_all, silver_dir / "lisa_clusters.parquet")

        diag_report = {
            "layer": "silver_spatial_diagnostics",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "mlflow_run_id": run.info.run_id,
            "mlflow_experiment": mlflow_meta["experiment_name"],
            "mean_morans_i_log_price": round(mean_i_log, 6),
            "mean_morans_i_raw_price": round(mean_i_raw, 6),
            "lisa_clusters_path": str(lisa_path),
            "snapshots": results,
        }
        diag_path = silver_dir / "morans_i_diagnostics.json"
        with diag_path.open("w", encoding="utf-8") as fh:
            json.dump(diag_report, fh, indent=2)
        mlflow.log_artifact(str(diag_path))

    print(
        f"\nLogged Moran's I diagnostics to MLflow (run_id={diag_report['mlflow_run_id']}) "
        f"and saved {diag_path} in {diag_report['elapsed_sec']:.1f}s."
    )
    return diag_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2C: Global & Local Moran's I Spatial Autocorrelation Diagnostics"
    )
    parser.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--permutations", type=int, default=199)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_spatial_diagnostics(
        pipeline_config_path=args.pipeline_config,
        model_config_path=args.model_config,
        permutations=args.permutations,
    )


if __name__ == "__main__":
    main()
