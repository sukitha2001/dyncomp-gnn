"""Phase 2A: Silver Layer — Panel Cleaning, Imputation, Booking Proxies & Zombie Filtering.

Transforms Bronze listings & calendar partitions into a clean, leak-free Silver panel:
  1. Normalizes nightly GBP prices (preferring numeric price_quote_price_per_night with
     currency-stripped price fallback) and standardizes all date/boolean/bathroom fields.
  2. Computes per-snapshot forward calendar & backward-looking cross-snapshot booking-pressure
     proxies via DuckDB (no future leakage).
  3. Performs strictly per-snapshot hierarchical median imputation for physical attributes,
     excluding zero-shot hold-out boroughs from the global fallback median.
  4. Flags and filters price glitches and inactive "zombie" listings.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import get_duckdb_connection, load_yaml, set_global_seed, write_parquet_df

IMPUTE_NUMERIC_COLS = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms_num",
    "minimum_nights",
    "maximum_nights",
]

_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def parse_bathrooms_text(value: Any) -> float:
    """Parse InsideAirbnb bathrooms_text (e.g., '1.5 shared baths', 'Half-bath') to float."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip().lower()
    if not text or text in ("nan", "none"):
        return np.nan
    if "half-bath" in text or "half bath" in text:
        return 0.5
    match = _NUM_RE.search(text)
    if match:
        return float(match.group(1))
    return np.nan


def discover_bronze_snapshots(bronze_dir: Path, table_name: str = "listings") -> list[str]:
    """Return sorted snapshot dates present in data/bronze/<table>/."""
    table_dir = bronze_dir / table_name
    if not table_dir.exists():
        return []
    dates = []
    for entry in table_dir.iterdir():
        if entry.is_dir() and entry.name.startswith("snapshot_date="):
            pq = entry / "data.parquet"
            if pq.exists():
                dates.append(entry.name.split("=", 1)[1])
    return sorted(dates)


def _extract_listings_snapshot(conn, listings_pq: Path, snapshot_date: str) -> pd.DataFrame:
    """Extract and normalize core columns from a single Bronze listings Parquet partition."""
    escaped = str(listings_pq).replace("'", "''")
    cols = {
        row[0]
        for row in conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{escaped}')").fetchall()
    }

    has_quote_price = "price_quote_price_per_night" in cols
    price_expr = (
        """
        COALESCE(
            TRY_CAST(price_quote_price_per_night AS DOUBLE),
            TRY_CAST(REGEXP_REPLACE(CAST(price AS VARCHAR), '[^0-9.]', '', 'g') AS DOUBLE)
        )
        """
        if has_quote_price
        else "TRY_CAST(REGEXP_REPLACE(CAST(price AS VARCHAR), '[^0-9.]', '', 'g') AS DOUBLE)"
    )

    def _opt(col_name: str, sql_type: str = "VARCHAR") -> str:
        if col_name in cols:
            return f'TRY_CAST("{col_name}" AS {sql_type}) AS "{col_name}"'
        return f'CAST(NULL AS {sql_type}) AS "{col_name}"'

    query = f"""
        SELECT
            CAST('{snapshot_date}' AS DATE) AS snapshot_date,
            CAST(id AS BIGINT) AS listing_id,
            TRY_CAST(last_scraped AS DATE) AS last_scraped,
            CAST(neighbourhood_cleansed AS VARCHAR) AS neighbourhood_cleansed,
            TRY_CAST(latitude AS DOUBLE) AS latitude,
            TRY_CAST(longitude AS DOUBLE) AS longitude,
            CAST(room_type AS VARCHAR) AS room_type,
            {_opt("property_type", "VARCHAR")},
            {price_expr} AS price_gbp,
            {_opt("accommodates", "DOUBLE")},
            {_opt("bedrooms", "DOUBLE")},
            {_opt("beds", "DOUBLE")},
            {_opt("bathrooms", "DOUBLE")},
            {_opt("bathrooms_text", "VARCHAR")},
            {_opt("minimum_nights", "DOUBLE")},
            {_opt("maximum_nights", "DOUBLE")},
            {_opt("availability_30", "DOUBLE")},
            {_opt("availability_60", "DOUBLE")},
            {_opt("availability_90", "DOUBLE")},
            {_opt("availability_365", "DOUBLE")},
            {_opt("number_of_reviews", "DOUBLE")},
            {_opt("number_of_reviews_ltm", "DOUBLE")},
            {_opt("number_of_reviews_l30d", "DOUBLE")},
            {_opt("review_scores_rating", "DOUBLE")},
            {_opt("review_scores_cleanliness", "DOUBLE")},
            {_opt("review_scores_location", "DOUBLE")},
            {_opt("review_scores_value", "DOUBLE")},
            {_opt("reviews_per_month", "DOUBLE")},
            {_opt("first_review", "DATE")},
            {_opt("last_review", "DATE")},
            {_opt("host_id", "BIGINT")},
            {_opt("host_since", "DATE")},
            {_opt("host_listings_count", "DOUBLE")},
            CASE
                WHEN LOWER(CAST(host_is_superhost AS VARCHAR)) IN ('t', 'true', '1') THEN 1
                WHEN LOWER(CAST(host_is_superhost AS VARCHAR)) IN ('f', 'false', '0') THEN 0
                ELSE NULL
            END AS host_is_superhost
        FROM read_parquet('{escaped}')
    """
    df = conn.execute(query).df()

    # Parse bathrooms_num from bathrooms_text with fallback to numeric bathrooms
    parsed_bath = df["bathrooms_text"].map(parse_bathrooms_text)
    df["bathrooms_num"] = parsed_bath.combine_first(df["bathrooms"])
    df["is_shared_bath"] = (
        df["bathrooms_text"].fillna("").astype(str).str.lower().str.contains("shared").astype(int)
    )

    # Derived as-of-t host tenure and review recency (strictly <= snapshot_date)
    snap_ts = pd.Timestamp(snapshot_date)
    host_since = pd.to_datetime(df["host_since"], errors="coerce")
    df["host_tenure_days"] = (snap_ts - host_since).dt.days.clip(lower=0)

    last_review = pd.to_datetime(df["last_review"], errors="coerce")
    df["days_since_last_review_meta"] = (snap_ts - last_review).dt.days.clip(lower=0)

    return df


def _compute_calendar_proxies(
    conn,
    cal_pq: Path,
    snapshot_date: str,
    prev_cal_pq: Path | None = None,
) -> pd.DataFrame:
    """Compute within-snapshot and backward-looking cross-snapshot calendar proxies in DuckDB."""
    escaped = str(cal_pq).replace("'", "''")

    # 1. Within-snapshot forward availability & day-to-day transition dynamics
    within_query = f"""
        WITH ordered AS (
            SELECT
                CAST(listing_id AS BIGINT) AS listing_id,
                CAST(date AS DATE) AS cal_date,
                CAST(available AS BOOLEAN) AS available,
                TRY_CAST(minimum_nights AS DOUBLE) AS minimum_nights,
                DATEDIFF('day', DATE '{snapshot_date}', CAST(date AS DATE)) AS horizon_day,
                LAG(CAST(available AS BOOLEAN)) OVER (
                    PARTITION BY listing_id ORDER BY date
                ) AS prev_day_available
            FROM read_parquet('{escaped}')
            WHERE CAST(date AS DATE) >= DATE '{snapshot_date}'
        )
        SELECT
            listing_id,
            AVG(CASE WHEN horizon_day < 30 THEN CAST(available AS DOUBLE) END) AS cal_avail_rate_30d,
            AVG(CASE WHEN horizon_day < 60 THEN CAST(available AS DOUBLE) END) AS cal_avail_rate_60d,
            AVG(CASE WHEN horizon_day < 90 THEN CAST(available AS DOUBLE) END) AS cal_avail_rate_90d,
            AVG(CAST(available AS DOUBLE)) AS cal_avail_rate_365d,
            SUM(
                CASE
                    WHEN horizon_day < 90
                     AND prev_day_available IS NOT NULL
                     AND available <> prev_day_available
                    THEN 1 ELSE 0
                END
            ) AS cal_day_transitions_90d,
            MEDIAN(CASE WHEN horizon_day < 90 THEN minimum_nights END) AS cal_min_nights_median_90d,
            COUNT(*) AS cal_days_observed
        FROM ordered
        GROUP BY listing_id
    """
    df_cal = conn.execute(within_query).df()
    df_cal["cal_booking_pressure_30d"] = 1.0 - df_cal["cal_avail_rate_30d"]
    df_cal["cal_booking_pressure_90d"] = 1.0 - df_cal["cal_avail_rate_90d"]

    # 2. Backward-looking cross-snapshot booking pickup proxy (t_prev -> t, zero leakage)
    if prev_cal_pq is not None and prev_cal_pq.exists():
        escaped_prev = str(prev_cal_pq).replace("'", "''")
        cross_query = f"""
            WITH cur AS (
                SELECT
                    CAST(listing_id AS BIGINT) AS listing_id,
                    CAST(date AS DATE) AS cal_date,
                    CAST(available AS BOOLEAN) AS avail_now
                FROM read_parquet('{escaped}')
                WHERE CAST(date AS DATE) >= DATE '{snapshot_date}'
                  AND CAST(date AS DATE) < DATE '{snapshot_date}' + INTERVAL 90 DAY
            ),
            prev AS (
                SELECT
                    CAST(listing_id AS BIGINT) AS listing_id,
                    CAST(date AS DATE) AS cal_date,
                    CAST(available AS BOOLEAN) AS avail_prev
                FROM read_parquet('{escaped_prev}')
                WHERE CAST(date AS DATE) >= DATE '{snapshot_date}'
                  AND CAST(date AS DATE) < DATE '{snapshot_date}' + INTERVAL 90 DAY
            )
            SELECT
                cur.listing_id,
                COUNT(*) AS cal_overlap_days_90d,
                SUM(CASE WHEN prev.avail_prev AND NOT cur.avail_now THEN 1 ELSE 0 END)
                    AS cal_booked_flips_90d,
                SUM(CASE WHEN prev.avail_prev <> cur.avail_now THEN 1 ELSE 0 END)
                    AS cal_total_avail_flips_90d,
                SUM(CASE WHEN prev.avail_prev THEN 1 ELSE 0 END)
                    AS cal_prev_avail_days_90d
            FROM cur
            INNER JOIN prev
                ON cur.listing_id = prev.listing_id
               AND cur.cal_date = prev.cal_date
            GROUP BY cur.listing_id
        """
        df_cross = conn.execute(cross_query).df()
        df_cross["booking_pickup_rate_90d"] = np.where(
            df_cross["cal_prev_avail_days_90d"] > 0,
            df_cross["cal_booked_flips_90d"] / df_cross["cal_prev_avail_days_90d"],
            np.nan,
        )
        df_cal = df_cal.merge(
            df_cross[
                [
                    "listing_id",
                    "cal_overlap_days_90d",
                    "cal_booked_flips_90d",
                    "cal_total_avail_flips_90d",
                    "booking_pickup_rate_90d",
                ]
            ],
            on="listing_id",
            how="left",
        )
    else:
        df_cal["cal_overlap_days_90d"] = np.nan
        df_cal["cal_booked_flips_90d"] = np.nan
        df_cal["cal_total_avail_flips_90d"] = np.nan
        df_cal["booking_pickup_rate_90d"] = np.nan

    return df_cal


def impute_physical_attributes_per_snapshot(
    df: pd.DataFrame,
    holdout_boroughs: list[str],
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Strictly per-snapshot hierarchical median imputation without spatial hold-out leakage."""
    out = df.copy()
    holdout_set = set(holdout_boroughs)
    train_borough_mask = ~out["neighbourhood_cleansed"].isin(holdout_set)
    missing_audit: dict[str, dict[str, float]] = {}

    for col in IMPUTE_NUMERIC_COLS:
        was_missing = out[col].isna()
        before_rate = float(was_missing.mean())
        out[f"{col}_was_missing"] = was_missing.astype(np.int8)

        # Level 1: (borough, room_type) median within this snapshot
        med_br = out.groupby(["neighbourhood_cleansed", "room_type"])[col].transform("median")
        out[col] = out[col].fillna(med_br)

        # Level 2: borough median within this snapshot
        med_b = out.groupby("neighbourhood_cleansed")[col].transform("median")
        out[col] = out[col].fillna(med_b)

        # Level 3: global fallback computed strictly on non-holdout boroughs
        global_med = float(out.loc[train_borough_mask, col].median())
        if np.isnan(global_med):
            global_med = 1.0
        out[col] = out[col].fillna(global_med)

        missing_audit[col] = {
            "missing_rate_before": round(before_rate, 6),
            "missing_rate_after": round(float(out[col].isna().mean()), 6),
            "global_fallback_median": round(global_med, 4),
        }

    # Also fill host_is_superhost & host_tenure_days safely with indicators
    out["host_is_superhost_was_missing"] = out["host_is_superhost"].isna().astype(np.int8)
    out["host_is_superhost"] = out["host_is_superhost"].fillna(0).astype(np.int8)

    out["host_tenure_days_was_missing"] = out["host_tenure_days"].isna().astype(np.int8)
    tenure_med = float(out.loc[train_borough_mask, "host_tenure_days"].median())
    out["host_tenure_days"] = out["host_tenure_days"].fillna(
        0.0 if np.isnan(tenure_med) else tenure_med
    )

    return out, missing_audit


def flag_zombies_and_glitches(
    panel_df: pd.DataFrame,
    cleaning_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Flag price glitches and inactive zombie listings strictly using info <= t."""
    df = panel_df.sort_values(["listing_id", "snapshot_date"]).reset_index(drop=True)

    price_min = float(cleaning_cfg.get("price_gbp_min", 10.0))
    price_max = float(cleaning_cfg.get("price_gbp_max", 5000.0))
    zombie_cfg = cleaning_cfg.get("zombie_filter", {})
    max_avail_changes = int(zombie_cfg.get("max_availability_changes", 0))

    df["is_price_missing"] = df["price_gbp"].isna()
    df["is_price_glitch"] = (~df["is_price_missing"]) & (
        (df["price_gbp"] < price_min) | (df["price_gbp"] > price_max)
    )

    # Strictly backward-looking price change from previous snapshot
    prev_price = df.groupby("listing_id")["price_gbp"].shift(1)
    df["price_flat_vs_prev"] = (
        df["price_gbp"].notna()
        & prev_price.notna()
        & ((df["price_gbp"] - prev_price).abs() < 1e-6)
    )

    # Condition A: Completely unavailable all year (cal_avail_rate_365d == 0) + zero LTM reviews
    no_ltm_reviews = df["number_of_reviews_ltm"].fillna(0) <= 0
    dead_calendar = (df["cal_avail_rate_365d"].fillna(0.0) <= 0.0) & no_ltm_reviews

    # Condition B: Flat asking price vs previous snapshot + zero cross-snapshot availability
    # movement + zero within-90d availability transitions + zero LTM reviews
    zero_avail_movement = (
        df["cal_total_avail_flips_90d"].notna()
        & (df["cal_total_avail_flips_90d"] <= max_avail_changes)
        & (df["cal_day_transitions_90d"].fillna(0) <= max_avail_changes)
    )
    flat_inactive_zombie = df["price_flat_vs_prev"] & zero_avail_movement & no_ltm_reviews

    df["is_zombie"] = (dead_calendar | flat_inactive_zombie).astype(bool)
    return df


def run_silver_cleaning(config_path: str | Path) -> dict[str, Any]:
    """Build Silver listings panel (full + filtered clean) from Bronze Parquet."""
    t0 = time.perf_counter()
    pipeline_cfg = load_yaml(config_path)
    set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    paths_cfg = pipeline_cfg.get("paths", {})
    bronze_dir = Path(paths_cfg.get("bronze_dir", "data/bronze"))
    silver_dir = Path(paths_cfg.get("silver_dir", "data/silver"))
    silver_dir.mkdir(parents=True, exist_ok=True)

    cleaning_cfg = pipeline_cfg.get("cleaning", {})
    holdout_boroughs = pipeline_cfg.get("splits", {}).get("zero_shot_holdout_boroughs", [])

    dates = discover_bronze_snapshots(bronze_dir, "listings")
    if not dates:
        raise RuntimeError(f"No Bronze listings partitions found under {bronze_dir}/listings/.")

    print(f"=== Phase 2A: Silver Panel Cleaning ({len(dates)} snapshots) ===")
    conn = get_duckdb_connection()
    frames: list[pd.DataFrame] = []
    imputation_audit: dict[str, Any] = {}

    try:
        prev_cal_pq: Path | None = None
        for snap_date in dates:
            t_snap = time.perf_counter()
            listings_pq = bronze_dir / "listings" / f"snapshot_date={snap_date}" / "data.parquet"
            cal_pq = bronze_dir / "calendar" / f"snapshot_date={snap_date}" / "data.parquet"

            df_list = _extract_listings_snapshot(conn, listings_pq, snap_date)
            df_cal = _compute_calendar_proxies(conn, cal_pq, snap_date, prev_cal_pq=prev_cal_pq)
            df_merged = df_list.merge(df_cal, on="listing_id", how="left")
            df_imputed, imp_stats = impute_physical_attributes_per_snapshot(
                df_merged, holdout_boroughs=holdout_boroughs
            )
            imputation_audit[snap_date] = imp_stats
            frames.append(df_imputed)
            prev_cal_pq = cal_pq

            print(
                f"  - {snap_date}: {len(df_imputed):,} listings merged with calendar proxies "
                f"({time.perf_counter() - t_snap:.1f}s)"
            )
    finally:
        conn.close()

    panel_full = pd.concat(frames, ignore_index=True)
    panel_full = flag_zombies_and_glitches(panel_full, cleaning_cfg=cleaning_cfg)

    # Clean modeling panel: valid non-glitch GBP price and non-zombie active listings
    clean_mask = (
        (~panel_full["is_price_missing"])
        & (~panel_full["is_price_glitch"])
        & (~panel_full["is_zombie"])
    )
    panel_clean = panel_full.loc[clean_mask].copy().reset_index(drop=True)
    panel_clean["log_price_gbp"] = np.log1p(panel_clean["price_gbp"])

    full_path = write_parquet_df(panel_full, silver_dir / "listings_panel_full.parquet")
    clean_path = write_parquet_df(panel_clean, silver_dir / "listings_panel.parquet")

    # Build per-snapshot audit summary
    snap_summaries: dict[str, Any] = {}
    print("\nSilver Cleaning Audit Summary:")
    header = (
        f"{'Snapshot':<12} {'Total':>9} {'PriceNull':>10} {'Glitch':>8} "
        f"{'Zombie':>9} {'CleanActive':>12} {'Med GBP':>9}"
    )
    print(header)
    print("-" * len(header))
    for snap_date in dates:
        sub = panel_full[panel_full["snapshot_date"].astype(str) == snap_date]
        sub_clean = panel_clean[panel_clean["snapshot_date"].astype(str) == snap_date]
        med_price = float(sub_clean["price_gbp"].median()) if len(sub_clean) > 0 else float("nan")
        med_str = f"£{med_price:.1f}" if not np.isnan(med_price) else "N/A"
        snap_summaries[snap_date] = {
            "total_rows": int(len(sub)),
            "price_missing": int(sub["is_price_missing"].sum()),
            "price_glitch": int(sub["is_price_glitch"].sum()),
            "zombie_flagged": int(sub["is_zombie"].sum()),
            "clean_active_rows": int(len(sub_clean)),
            "median_price_gbp": None if np.isnan(med_price) else round(med_price, 2),
        }
        print(
            f"{snap_date:<12} {len(sub):>9,} {int(sub['is_price_missing'].sum()):>10,} "
            f"{int(sub['is_price_glitch'].sum()):>8,} {int(sub['is_zombie'].sum()):>9,} "
            f"{len(sub_clean):>12,} {med_str:>9}"
        )

    audit = {
        "layer": "silver_clean_panel",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "full_panel_path": str(full_path),
        "clean_panel_path": str(clean_path),
        "total_full_rows": int(len(panel_full)),
        "total_clean_rows": int(len(panel_clean)),
        "snapshots": snap_summaries,
        "imputation_audit": imputation_audit,
    }
    audit_path = silver_dir / "clean_panel_audit.json"
    with audit_path.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    print(
        f"\nSaved: {full_path} ({len(panel_full):,} rows) and "
        f"{clean_path} ({len(panel_clean):,} rows) in {audit['elapsed_sec']:.1f}s."
    )
    return audit


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2A: Silver Panel Cleaning & Zombie Filtering")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_silver_cleaning(args.config)


if __name__ == "__main__":
    main()
