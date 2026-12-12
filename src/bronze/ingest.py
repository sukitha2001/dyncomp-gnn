"""Phase 1: Bronze Layer — Immutable InsideAirbnb Ingestion & Data Contracts.

Reads raw InsideAirbnb CSV / CSV.GZ snapshots via DuckDB, enforces strict schema
and Greater London geographic contracts, writes ZSTD-compressed Hive-partitioned
Parquet files to data/bronze/, and emits SHA256 checksum + null-rate manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.io import (
    discover_raw_snapshots,
    get_duckdb_connection,
    load_yaml,
    resolve_raw_table_file,
    set_global_seed,
)

TABLE_DATE_COLUMNS = {
    "listings": "last_scraped",
    "calendar": "date",
    "reviews": "date",
}

TABLE_KEY_COLUMNS = {
    "listings": ["id"],
    "calendar": ["listing_id", "date"],
    "reviews": ["listing_id", "id", "date"],
}


class DataContractError(RuntimeError):
    """Raised when a raw InsideAirbnb table violates a Bronze data contract."""


def compute_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream-compute the SHA256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sql_escape(path: Path) -> str:
    return str(path).replace("'", "''")


def _read_csv_expr(file_path: Path, table_name: str) -> str:
    """Build a DuckDB read_csv_auto expression suited to InsideAirbnb tables."""
    escaped = _sql_escape(file_path)
    # InsideAirbnb listings/reviews contain long quoted multiline text fields.
    # sample_size=20000 prevents premature type inference; strict_mode=false handles
    # occasional unescaped quotes in free-text comments while preserving valid rows.
    if table_name in ("listings", "reviews"):
        return (
            f"read_csv_auto('{escaped}', header=true, sample_size=20000, "
            f"strict_mode=false, ignore_errors=true)"
        )
    return f"read_csv_auto('{escaped}', header=true, sample_size=20000)"


def _validate_and_audit_parquet(
    conn,
    parquet_path: Path,
    table_name: str,
    snapshot_date: str,
    contracts_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Enforce Bronze data contracts and compute null rates + summary stats."""
    escaped_pq = _sql_escape(parquet_path)

    # 1. Schema & required columns contract
    desc_rows = conn.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{escaped_pq}')"
    ).fetchall()
    schema = {row[0]: row[1] for row in desc_rows}
    col_names = list(schema.keys())

    required_cols = contracts_cfg.get("required_columns", {}).get(table_name, [])
    missing_cols = [c for c in required_cols if c not in schema]
    if missing_cols:
        raise DataContractError(
            f"[{snapshot_date}/{table_name}] Missing required columns: {missing_cols}"
        )

    # 2. Non-empty table contract + single-pass null counts for every column
    null_exprs = ", ".join(
        f'SUM(CASE WHEN "{col}" IS NULL THEN 1 ELSE 0 END) AS "null_{idx}"'
        for idx, col in enumerate(col_names)
    )
    audit_row = conn.execute(
        f"SELECT COUNT(*) AS row_count, {null_exprs} FROM read_parquet('{escaped_pq}')"
    ).fetchone()

    row_count = int(audit_row[0])
    if row_count <= 0:
        raise DataContractError(f"[{snapshot_date}/{table_name}] Table is empty (0 rows).")

    null_rates: dict[str, float] = {}
    for idx, col in enumerate(col_names):
        null_cnt = int(audit_row[idx + 1])
        null_rates[col] = round(null_cnt / row_count, 6)

    # 3. Primary key non-null contract
    key_cols = TABLE_KEY_COLUMNS.get(table_name, [])
    key_nulls = {c: null_rates[c] for c in key_cols if c in null_rates and null_rates[c] > 0.0}
    if key_nulls:
        raise DataContractError(
            f"[{snapshot_date}/{table_name}] Non-zero null rate in key columns: {key_nulls}"
        )

    # 4. Date range audit
    date_col = TABLE_DATE_COLUMNS.get(table_name)
    date_range = None
    if date_col and date_col in schema:
        min_d, max_d = conn.execute(
            f'SELECT MIN("{date_col}"), MAX("{date_col}") FROM read_parquet(\'{escaped_pq}\')'
        ).fetchone()
        date_range = {
            "column": date_col,
            "min": str(min_d) if min_d is not None else None,
            "max": str(max_d) if max_d is not None else None,
        }

    # 5. Greater London coordinate bounds contract (listings only)
    geo_audit = None
    if table_name == "listings":
        bounds = contracts_cfg.get("london_bounds", {})
        lat_min = float(bounds.get("lat_min", 51.28))
        lat_max = float(bounds.get("lat_max", 51.70))
        lon_min = float(bounds.get("lon_min", -0.52))
        lon_max = float(bounds.get("lon_max", 0.34))

        geo_row = conn.execute(
            f"""
            SELECT
                MIN(TRY_CAST(latitude AS DOUBLE)) AS min_lat,
                MAX(TRY_CAST(latitude AS DOUBLE)) AS max_lat,
                MIN(TRY_CAST(longitude AS DOUBLE)) AS min_lon,
                MAX(TRY_CAST(longitude AS DOUBLE)) AS max_lon,
                SUM(
                    CASE
                        WHEN TRY_CAST(latitude AS DOUBLE) IS NULL
                          OR TRY_CAST(longitude AS DOUBLE) IS NULL
                          OR TRY_CAST(latitude AS DOUBLE) < {lat_min}
                          OR TRY_CAST(latitude AS DOUBLE) > {lat_max}
                          OR TRY_CAST(longitude AS DOUBLE) < {lon_min}
                          OR TRY_CAST(longitude AS DOUBLE) > {lon_max}
                        THEN 1 ELSE 0
                    END
                ) AS out_of_bounds_count
            FROM read_parquet('{escaped_pq}')
            """
        ).fetchone()
        out_of_bounds = int(geo_row[4])
        if out_of_bounds > 0:
            raise DataContractError(
                f"[{snapshot_date}/listings] {out_of_bounds} row(s) violate Greater London "
                f"bounds lat=[{lat_min}, {lat_max}], lon=[{lon_min}, {lon_max}]."
            )
        geo_audit = {
            "lat_min": round(float(geo_row[0]), 6),
            "lat_max": round(float(geo_row[1]), 6),
            "lon_min": round(float(geo_row[2]), 6),
            "lon_max": round(float(geo_row[3]), 6),
            "out_of_bounds_count": out_of_bounds,
            "contract_bounds": {
                "lat_min": lat_min,
                "lat_max": lat_max,
                "lon_min": lon_min,
                "lon_max": lon_max,
            },
        }

    # Summarize highest-null columns for compact console display while keeping full map in manifest
    required_null_rates = {c: null_rates[c] for c in required_cols if c in null_rates}

    return {
        "row_count": row_count,
        "column_count": len(col_names),
        "schema": schema,
        "date_range": date_range,
        "geo_audit": geo_audit,
        "required_null_rates": required_null_rates,
        "null_rates": null_rates,
        "contracts_passed": True,
    }


def _load_existing_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None


def ingest_snapshot_table(
    conn,
    raw_file: Path,
    bronze_dir: Path,
    snapshot_date: str,
    table_name: str,
    contracts_cfg: dict[str, Any],
    existing_entry: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest one raw snapshot table into an immutable Bronze Parquet partition."""
    t0 = time.perf_counter()
    raw_sha256 = compute_sha256(raw_file)
    raw_size_bytes = raw_file.stat().st_size

    out_dir = bronze_dir / table_name / f"snapshot_date={snapshot_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "data.parquet"

    # Immutability check: reuse verified partition if raw checksum & output checksum match
    if (
        not force
        and out_parquet.exists()
        and existing_entry is not None
        and existing_entry.get("raw_sha256") == raw_sha256
        and existing_entry.get("contracts_passed") is True
    ):
        existing_pq_sha = compute_sha256(out_parquet)
        if existing_entry.get("bronze_sha256") == existing_pq_sha:
            reused = dict(existing_entry)
            reused["status"] = "skipped_unchanged"
            reused["elapsed_sec"] = round(time.perf_counter() - t0, 2)
            return reused

    tmp_parquet = out_dir / ".data.tmp.parquet"
    if tmp_parquet.exists():
        tmp_parquet.unlink()

    read_expr = _read_csv_expr(raw_file, table_name)
    escaped_tmp = _sql_escape(tmp_parquet)

    try:
        conn.execute(
            f"""
            COPY (
                SELECT
                    CAST('{snapshot_date}' AS DATE) AS snapshot_date,
                    *
                FROM {read_expr}
            )
            TO '{escaped_tmp}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        audit = _validate_and_audit_parquet(
            conn=conn,
            parquet_path=tmp_parquet,
            table_name=table_name,
            snapshot_date=snapshot_date,
            contracts_cfg=contracts_cfg,
        )
        tmp_parquet.replace(out_parquet)
    except Exception:
        if tmp_parquet.exists():
            tmp_parquet.unlink()
        raise

    bronze_sha256 = compute_sha256(out_parquet)
    bronze_size_bytes = out_parquet.stat().st_size
    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "table": table_name,
        "snapshot_date": snapshot_date,
        "status": "ingested",
        "raw_file": str(raw_file),
        "raw_size_bytes": raw_size_bytes,
        "raw_size_mb": round(raw_size_bytes / (1024 * 1024), 2),
        "raw_sha256": raw_sha256,
        "bronze_file": str(out_parquet),
        "bronze_size_bytes": bronze_size_bytes,
        "bronze_size_mb": round(bronze_size_bytes / (1024 * 1024), 2),
        "bronze_sha256": bronze_sha256,
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed,
        **audit,
    }


def _compute_schema_drift(snapshots_manifest: dict[str, Any], tables: list[str]) -> dict[str, Any]:
    """Detect columns that differ across snapshots for each table."""
    drift_report: dict[str, Any] = {}
    dates = sorted(snapshots_manifest.keys())
    for table in tables:
        col_by_date: dict[str, set[str]] = {}
        for d in dates:
            entry = snapshots_manifest[d].get("tables", {}).get(table)
            if entry and "schema" in entry:
                col_by_date[d] = set(entry["schema"].keys())
        if len(col_by_date) < 2:
            drift_report[table] = {"has_drift": False, "varying_columns": {}}
            continue
        all_cols = set().union(*col_by_date.values())
        common_cols = set.intersection(*col_by_date.values())
        varying = sorted(all_cols - common_cols)
        drift_report[table] = {
            "has_drift": len(varying) > 0,
            "varying_columns": {
                col: [d for d in dates if col in col_by_date.get(d, set())]
                for col in varying
            },
        }
    return drift_report


def _print_audit_summary(master_manifest: dict[str, Any]) -> None:
    """Print a clean snapshot audit table to stdout."""
    print("\n=== Phase 1 Bronze Layer Audit Summary ===")
    header = (
        f"{'Snapshot':<12} {'Table':<10} {'Status':<17} {'Rows':>12} "
        f"{'Cols':>5} {'Raw MB':>8} {'Pq MB':>8} {'Key/Req Nulls':>14} {'Time':>6}"
    )
    print(header)
    print("-" * len(header))

    total_rows = 0
    total_raw_mb = 0.0
    total_pq_mb = 0.0

    for snap_date, snap_data in sorted(master_manifest["snapshots"].items()):
        for table_name, entry in snap_data["tables"].items():
            req_nulls = entry.get("required_null_rates", {})
            max_req_null = max(req_nulls.values()) if req_nulls else 0.0
            null_str = f"max {max_req_null * 100:.2f}%"
            print(
                f"{snap_date:<12} {table_name:<10} {entry['status']:<17} "
                f"{entry['row_count']:>12,} {entry['column_count']:>5} "
                f"{entry['raw_size_mb']:>8.1f} {entry['bronze_size_mb']:>8.1f} "
                f"{null_str:>14} {entry['elapsed_sec']:>5.1f}s"
            )
            total_rows += entry["row_count"]
            total_raw_mb += entry["raw_size_mb"]
            total_pq_mb += entry["bronze_size_mb"]

    print("-" * len(header))
    print(
        f"Total: {len(master_manifest['snapshots'])} snapshots | {total_rows:,} rows | "
        f"Raw {total_raw_mb:.1f} MB -> Bronze Parquet {total_pq_mb:.1f} MB"
    )

    # Report listings price null rates and schema drift
    print("\nListings key column null rates & London bounds:")
    for snap_date, snap_data in sorted(master_manifest["snapshots"].items()):
        listings = snap_data["tables"].get("listings")
        if listings:
            price_null = listings["null_rates"].get("price", 0.0) * 100
            geo = listings["geo_audit"]
            print(
                f"  - {snap_date}: price null={price_null:.2f}% | "
                f"lat=[{geo['lat_min']:.4f}, {geo['lat_max']:.4f}], "
                f"lon=[{geo['lon_min']:.4f}, {geo['lon_max']:.4f}] | "
                f"out_of_bounds={geo['out_of_bounds_count']}"
            )

    drift = master_manifest.get("schema_drift", {})
    drifted_tables = [t for t, info in drift.items() if info.get("has_drift")]
    if drifted_tables:
        print("\nSchema drift detected across snapshots (preserved per-partition in Bronze):")
        for t in drifted_tables:
            cols = list(drift[t]["varying_columns"].keys())
            print(f"  - {t}: {len(cols)} varying column(s): {cols}")

    print(f"\nMaster manifest written to: {master_manifest['manifest_path']}")
    print("[PASS] Phase 1 Bronze ingestion and all data contracts succeeded.")


def run_bronze_ingestion(
    config_path: str | Path,
    snapshots_override: list[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run Bronze ingestion for all configured or discovered raw snapshots."""
    pipeline_cfg = load_yaml(config_path)
    set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    paths_cfg = pipeline_cfg.get("paths", {})
    raw_dir = Path(paths_cfg.get("raw_dir", "data/raw"))
    bronze_dir = Path(paths_cfg.get("bronze_dir", "data/bronze"))
    manifests_dir = bronze_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    snapshots_cfg = pipeline_cfg.get("snapshots", {})
    expected_tables = snapshots_cfg.get("expected_tables", ["listings", "calendar", "reviews"])
    contracts_cfg = pipeline_cfg.get("contracts", {})

    dates = discover_raw_snapshots(
        raw_dir,
        configured_dates=snapshots_override or snapshots_cfg.get("dates"),
    )
    if not dates:
        raise DataContractError(
            f"No YYYY-MM-DD raw snapshot directories found under {raw_dir}/."
        )

    print(
        f"Starting Bronze ingestion for {len(dates)} snapshot(s): {', '.join(dates)} "
        f"(force={force})"
    )

    conn = get_duckdb_connection()
    snapshots_manifest: dict[str, Any] = {}

    try:
        for snap_date in dates:
            snap_dir = raw_dir / snap_date
            snap_manifest_path = manifests_dir / f"snapshot_{snap_date}.json"
            prev_snap_manifest = _load_existing_manifest(snap_manifest_path) or {}
            prev_tables = prev_snap_manifest.get("tables", {})

            snap_tables_manifest: dict[str, Any] = {}
            print(f"\n[Bronze] Processing snapshot {snap_date}...")

            for table_name in expected_tables:
                raw_file = resolve_raw_table_file(snap_dir, table_name)
                if raw_file is None:
                    raise DataContractError(
                        f"[{snap_date}] Missing expected raw table '{table_name}' in {snap_dir}"
                    )
                entry = ingest_snapshot_table(
                    conn=conn,
                    raw_file=raw_file,
                    bronze_dir=bronze_dir,
                    snapshot_date=snap_date,
                    table_name=table_name,
                    contracts_cfg=contracts_cfg,
                    existing_entry=prev_tables.get(table_name),
                    force=force,
                )
                snap_tables_manifest[table_name] = entry
                print(
                    f"  - {table_name:<10} [{entry['status']}] "
                    f"{entry['row_count']:>11,} rows | "
                    f"{entry['bronze_size_mb']:>6.1f} MB | "
                    f"sha256={entry['bronze_sha256'][:12]}... ({entry['elapsed_sec']:.1f}s)"
                )

            snap_manifest = {
                "snapshot_date": snap_date,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "tables": snap_tables_manifest,
            }
            with snap_manifest_path.open("w", encoding="utf-8") as fh:
                json.dump(snap_manifest, fh, indent=2)

            snapshots_manifest[snap_date] = snap_manifest
    finally:
        conn.close()

    master_manifest_path = bronze_dir / "manifest.json"
    master_manifest = {
        "layer": "bronze",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(master_manifest_path),
        "snapshot_count": len(dates),
        "snapshot_dates": dates,
        "schema_drift": _compute_schema_drift(snapshots_manifest, expected_tables),
        "snapshots": snapshots_manifest,
    }
    with master_manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(master_manifest, fh, indent=2)

    _print_audit_summary(master_manifest)
    return master_manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1: Bronze Layer Ingestion (Raw InsideAirbnb CSV/CSV.GZ -> Parquet)"
    )
    parser.add_argument(
        "--config",
        default="configs/pipeline.yaml",
        help="Path to pipeline YAML configuration.",
    )
    parser.add_argument(
        "--snapshots",
        nargs="*",
        default=None,
        help="Optional explicit list of YYYY-MM-DD snapshot dates to ingest.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest and overwrite existing immutable Bronze partitions.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    try:
        run_bronze_ingestion(
            config_path=args.config,
            snapshots_override=args.snapshots,
            force=args.force,
        )
    except DataContractError as exc:
        print(f"\n[DATA CONTRACT FAILURE] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
