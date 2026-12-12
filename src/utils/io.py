"""Core I/O, configuration, deterministic seeding, MLflow, and DuckDB utilities."""

from __future__ import annotations

import argparse
import importlib.util
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SNAPSHOT_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

CORE_PACKAGES = [
    "duckdb",
    "pyarrow",
    "pandas",
    "numpy",
    "scipy",
    "sklearn",
    "yaml",
    "mlflow",
]

ML_AND_SPATIAL_PACKAGES = [
    "torch",
    "torch_geometric",
    "transformers",
    "lightgbm",
    "xgboost",
    "libpysal",
    "esda",
    "pytest",
]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def set_global_seed(seed: int = 42) -> int:
    """Set deterministic seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)

    return seed


def configure_mlflow(pipeline_cfg: dict[str, Any]) -> dict[str, str]:
    """Configure local MLflow SQLite tracking and return tracking metadata."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow_cfg = pipeline_cfg.get("mlflow", {})
    raw_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlruns/mlflow.db")
    experiment_name = mlflow_cfg.get("experiment_name", "dyncomp-gnn")

    if raw_uri.startswith("sqlite:///"):
        db_path = Path(raw_uri.removeprefix("sqlite:///")).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{db_path}"
    elif raw_uri.startswith("file:"):
        local_path = Path(raw_uri.removeprefix("file:")).resolve()
        local_path.mkdir(parents=True, exist_ok=True)
        tracking_uri = local_path.as_uri()
    else:
        tracking_uri = raw_uri

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)
    return {
        "tracking_uri": tracking_uri,
        "experiment_name": experiment_name,
        "experiment_id": str(experiment.experiment_id),
    }


def get_duckdb_connection(db_path: str | Path = ":memory:", threads: int | None = None):
    """Create a configured DuckDB connection."""
    import duckdb

    conn = duckdb.connect(str(db_path))
    if threads is not None:
        conn.execute(f"PRAGMA threads={int(threads)}")
    return conn


def write_parquet_df(df, path: str | Path, compression: str = "zstd") -> Path:
    """Write a pandas DataFrame to a Parquet file, creating parent directories."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, compression=compression)
    return out_path


def read_parquet_df(path: str | Path, columns: list[str] | None = None):
    """Read a Parquet file or dataset into a pandas DataFrame."""
    import pandas as pd

    return pd.read_parquet(Path(path), columns=columns)


def discover_raw_snapshots(
    raw_dir: str | Path,
    configured_dates: list[str] | None = None,
) -> list[str]:
    """Return sorted YYYY-MM-DD snapshot directories under data/raw/."""
    base = Path(raw_dir)
    if configured_dates:
        return sorted(str(d) for d in configured_dates)
    if not base.exists():
        return []
    dates = [
        entry.name
        for entry in base.iterdir()
        if entry.is_dir() and SNAPSHOT_DATE_PATTERN.match(entry.name)
    ]
    return sorted(dates)


def resolve_raw_table_file(snapshot_dir: Path, table_name: str) -> Path | None:
    """Locate <table>.csv.gz or <table>.csv inside a raw snapshot directory."""
    for suffix in (".csv.gz", ".csv"):
        candidate = snapshot_dir / f"{table_name}{suffix}"
        if candidate.exists():
            return candidate
    return None


def inspect_raw_snapshots_duckdb(pipeline_cfg: dict[str, Any]) -> dict[str, Any]:
    """Run a DuckDB smoke check on raw InsideAirbnb snapshots."""
    raw_dir = Path(pipeline_cfg.get("paths", {}).get("raw_dir", "data/raw"))
    snapshots_cfg = pipeline_cfg.get("snapshots", {})
    expected_tables = snapshots_cfg.get("expected_tables", ["listings", "calendar", "reviews"])
    dates = discover_raw_snapshots(raw_dir, snapshots_cfg.get("dates"))

    summary: dict[str, Any] = {
        "raw_dir": str(raw_dir),
        "snapshot_count": len(dates),
        "snapshots": {},
        "all_expected_present": len(dates) > 0,
    }

    if not dates:
        print(f"[RAW CHECK] No YYYY-MM-DD snapshot folders found in {raw_dir}/.")
        print("            Place 2-3 London InsideAirbnb snapshots in data/raw/<YYYY-MM-DD>/.")
        return summary

    conn = get_duckdb_connection()
    try:
        for snap_date in dates:
            snap_dir = raw_dir / snap_date
            snap_info: dict[str, Any] = {}
            print(f"\n[RAW CHECK] Snapshot {snap_date} ({snap_dir}):")
            for table in expected_tables:
                file_path = resolve_raw_table_file(snap_dir, table)
                if file_path is None:
                    print(f"  - {table}: MISSING (expected {table}.csv or {table}.csv.gz)")
                    snap_info[table] = {"status": "missing"}
                    summary["all_expected_present"] = False
                    continue

                escaped = str(file_path).replace("'", "''")
                row_count = conn.execute(
                    f"SELECT COUNT(*) FROM read_csv_auto('{escaped}', ignore_errors=true)"
                ).fetchone()[0]
                desc_rows = conn.execute(
                    f"DESCRIBE SELECT * FROM read_csv_auto('{escaped}', ignore_errors=true)"
                ).fetchall()
                columns = [row[0] for row in desc_rows]
                size_mb = file_path.stat().st_size / (1024 * 1024)

                print(
                    f"  - {table}: {file_path.name} | {row_count:,} rows | "
                    f"{len(columns)} cols | {size_mb:.1f} MB"
                )
                snap_info[table] = {
                    "status": "ok",
                    "file": str(file_path),
                    "rows": int(row_count),
                    "num_columns": len(columns),
                    "columns": columns,
                    "size_mb": round(size_mb, 2),
                }
            summary["snapshots"][snap_date] = snap_info
    finally:
        conn.close()

    return summary


def run_env_check(pipeline_config_path: str | Path, model_config_path: str | Path) -> int:
    """Verify Python runtime, directories, configs, packages, MLflow, and raw snapshots."""
    print("=== DynComp-GNN Environment Check (Phase 0) ===")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    # 1. Verify configs
    pipeline_cfg = load_yaml(pipeline_config_path)
    model_cfg = load_yaml(model_config_path)
    seed = set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))
    print(f"Configs loaded: {pipeline_config_path}, {model_config_path} (seed={seed})")

    # 2. Verify repository directories
    required_dirs = [
        "configs",
        "data/raw",
        "data/bronze",
        "data/silver",
        "data/gold",
        "src/utils",
        "src/bronze",
        "src/silver",
        "src/gold",
        "src/models",
        "src/eval",
        "tests",
    ]
    missing_dirs = [d for d in required_dirs if not Path(d).is_dir()]
    if missing_dirs:
        print(f"[FAIL] Missing directories: {missing_dirs}")
        return 1
    print(f"Directory layout: OK ({len(required_dirs)} directories verified)")

    # 3. Package availability check
    missing_core = []
    print("\nCore pipeline packages:")
    for pkg in CORE_PACKAGES:
        found = importlib.util.find_spec(pkg) is not None
        status = "OK" if found else "MISSING"
        print(f"  - {pkg:<16} {status}")
        if not found:
            missing_core.append(pkg)

    print("\nML / GNN / Spatial / Dev packages:")
    missing_optional = []
    for pkg in ML_AND_SPATIAL_PACKAGES:
        found = importlib.util.find_spec(pkg) is not None
        status = "OK" if found else "MISSING"
        print(f"  - {pkg:<16} {status}")
        if not found:
            missing_optional.append(pkg)

    # 4. MLflow tracking check (if installed)
    if "mlflow" not in missing_core:
        mlflow_meta = configure_mlflow(pipeline_cfg)
        print(
            f"\nMLflow tracking: OK (experiment='{mlflow_meta['experiment_name']}', "
            f"id={mlflow_meta['experiment_id']}, uri={mlflow_meta['tracking_uri']})"
        )
    else:
        print("\nMLflow tracking: SKIPPED (install mlflow to initialize local tracking store)")

    # 5. Raw snapshot check via DuckDB (if installed)
    if "duckdb" not in missing_core:
        inspect_raw_snapshots_duckdb(pipeline_cfg)
    else:
        print("\n[RAW CHECK] SKIPPED (install duckdb to run snapshot smoke check)")

    # Confirm model config keys are accessible
    quantiles = model_cfg.get("dyncomp_gnn", {}).get("quantiles", [])
    holdout_boroughs = pipeline_cfg.get("splits", {}).get("zero_shot_holdout_boroughs", [])
    print(f"\nConfigured quantiles: {quantiles}")
    print(f"Configured zero-shot hold-out boroughs: {holdout_boroughs}")

    if missing_core:
        print(
            f"\n[ACTION REQUIRED] Missing core packages: {', '.join(missing_core)}. "
            'Install them in your virtual environment (e.g., pip install -e ".[all]").'
        )
        return 1

    if missing_optional:
        print(
            f"\n[NOTE] Optional ML/spatial packages not yet installed: {', '.join(missing_optional)}."
        )

    print("\n[PASS] Core environment check succeeded.")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DynComp-GNN Phase 0 I/O & Environment Utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    env_p = subparsers.add_parser("env-check", help="Run full Phase 0 environment check")
    env_p.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    env_p.add_argument("--model-config", default="configs/model.yaml")

    raw_p = subparsers.add_parser("raw-check", help="Run DuckDB smoke check on data/raw/")
    raw_p.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "env-check":
        sys.exit(run_env_check(args.pipeline_config, args.model_config))
    elif args.command == "raw-check":
        pipeline_cfg = load_yaml(args.pipeline_config)
        summary = inspect_raw_snapshots_duckdb(pipeline_cfg)
        sys.exit(0 if summary["all_expected_present"] else 1)


if __name__ == "__main__":
    main()
