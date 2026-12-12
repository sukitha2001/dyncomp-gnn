"""Phase 2B: Silver Layer — Cached RoBERTa Inference & Recency-Decayed Sentiment State (RDSS).

Implements:
  1. review_id-level Parquet caching so unchanged reviews are never re-scored.
  2. Batched inference with a frozen pre-trained sentiment transformer
     (default: cardiffnlp/twitter-roberta-base-sentiment-latest).
  3. Strictly as-of-t Recency-Decayed Sentiment State (RDSS) with empirical Bayes
     shrinkage toward the as-of-t (borough, room_type) prior:
         s_i^(t) = lambda_i^(t) * r_bar_i^(t) + (1 - lambda_i^(t)) * mu_{borough(i), type(i)}^(t)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.io import get_duckdb_connection, load_yaml, read_parquet_df, set_global_seed, write_parquet_df

CACHE_COLUMNS = ["review_id", "sentiment_score", "p_neg", "p_neu", "p_pos", "model_name"]


def resolve_torch_device(device_pref: str = "auto") -> str:
    """Resolve 'auto' to mps -> cuda -> cpu."""
    import torch

    if device_pref != "auto":
        return device_pref
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_sentiment_cache(cache_path: str | Path) -> pd.DataFrame:
    """Load the review_id-level Parquet sentiment cache if it exists."""
    path = Path(cache_path)
    if not path.exists():
        return pd.DataFrame(columns=CACHE_COLUMNS)
    df = pd.read_parquet(path)
    if len(df) == 0:
        return pd.DataFrame(columns=CACHE_COLUMNS)
    df["review_id"] = df["review_id"].astype(np.int64)
    return df.drop_duplicates(subset=["review_id"], keep="last").reset_index(drop=True)


def save_sentiment_cache(cache_df: pd.DataFrame, cache_path: str | Path) -> Path:
    """Atomically persist the review_id sentiment cache to Parquet."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.parquet")
    out = cache_df[CACHE_COLUMNS].drop_duplicates(subset=["review_id"], keep="last").copy()
    out["review_id"] = out["review_id"].astype(np.int64)
    out.to_parquet(tmp_path, index=False, compression="zstd")
    tmp_path.replace(path)
    return path


class RoBERTaSentimentScorer:
    """Frozen pre-trained RoBERTa sentiment scorer returning scalar polarity in [-1, 1]."""

    def __init__(
        self,
        model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest",
        device: str = "auto",
        max_length: int = 192,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = resolve_torch_device(device)
        self.max_length = int(max_length)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.use_fp16 = self.device in ("cuda", "mps")
        if self.use_fp16:
            self.model = self.model.to(dtype=torch.float16, device=self.device)
        else:
            self.model = self.model.to(self.device)

        # Map label indices robustly from model config (handles neg/neu/pos or LABEL_0/1/2)
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.neg_idx = next((i for i, lbl in id2label.items() if "neg" in lbl), 0)
        self.neu_idx = next((i for i, lbl in id2label.items() if "neu" in lbl), 1)
        self.pos_idx = next((i for i, lbl in id2label.items() if "pos" in lbl), 2)

    def score_batch(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Score a batch of review strings -> (polarity, p_neg, p_neu, p_pos)."""
        import torch

        cleaned = [t if isinstance(t, str) and t.strip() else "" for t in texts]
        enc = self.tokenizer(
            cleaned,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = self.model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        p_neg = probs[:, self.neg_idx].astype(np.float32)
        p_neu = probs[:, self.neu_idx].astype(np.float32)
        p_pos = probs[:, self.pos_idx].astype(np.float32)
        polarity = (p_pos - p_neg).astype(np.float32)
        return polarity, p_neg, p_neu, p_pos


def score_uncached_reviews(
    reviews_to_consider: pd.DataFrame,
    cache_path: str | Path,
    scorer_fn: Callable[[list[str]], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    model_name: str,
    batch_size: int = 64,
    checkpoint_every_n: int = 5000,
    max_new_reviews: int | None = None,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Score only uncached review_ids and incrementally persist to Parquet cache."""
    cache_df = load_sentiment_cache(cache_path)
    cached_ids = set(cache_df["review_id"].tolist()) if len(cache_df) > 0 else set()

    unique_reviews = (
        reviews_to_consider[["review_id", "review_date", "comments"]]
        .dropna(subset=["review_id"])
        .drop_duplicates(subset=["review_id"], keep="first")
        .copy()
    )
    unique_reviews["review_id"] = unique_reviews["review_id"].astype(np.int64)

    uncached = unique_reviews[~unique_reviews["review_id"].isin(cached_ids)].copy()
    # Prioritize most recent reviews first so partial runs capture maximum exponential weight
    if "review_date" in uncached.columns:
        uncached = uncached.sort_values("review_date", ascending=False)

    total_candidates = len(unique_reviews)
    already_cached = total_candidates - len(uncached)
    total_uncached = len(uncached)

    if max_new_reviews is not None and max_new_reviews >= 0 and len(uncached) > max_new_reviews:
        uncached = uncached.iloc[:max_new_reviews].copy()

    newly_scored = 0

    if len(uncached) > 0:
        # Process in checkpoint-sized chunks, sorting within each chunk by text length
        # to minimize padding waste (2-3x faster on MPS/CUDA with identical outputs).
        chunk_size = max(int(checkpoint_every_n), int(batch_size))
        total_batches = math.ceil(len(uncached) / batch_size)
        pbar = (
            tqdm(total=total_batches, desc="RoBERTa review scoring", unit="batch")
            if show_progress
            else None
        )

        for chunk_start in range(0, len(uncached), chunk_size):
            chunk = uncached.iloc[chunk_start : chunk_start + chunk_size].copy()
            chunk_texts_raw = chunk["comments"].fillna("").astype(str)
            chunk["_text_len"] = chunk_texts_raw.str.len()
            chunk = chunk.sort_values("_text_len", ascending=True)

            review_ids = chunk["review_id"].to_numpy(dtype=np.int64)
            texts = chunk["comments"].fillna("").astype(str).tolist()
            chunk_frames: list[pd.DataFrame] = []

            for start in range(0, len(texts), batch_size):
                end = min(start + batch_size, len(texts))
                batch_texts = texts[start:end]
                batch_ids = review_ids[start:end]

                polarity, p_neg, p_neu, p_pos = scorer_fn(batch_texts)
                chunk_frames.append(
                    pd.DataFrame(
                        {
                            "review_id": batch_ids,
                            "sentiment_score": polarity,
                            "p_neg": p_neg,
                            "p_neu": p_neu,
                            "p_pos": p_pos,
                            "model_name": model_name,
                        }
                    )
                )
                newly_scored += len(batch_ids)
                if pbar is not None:
                    pbar.update(1)

            if chunk_frames:
                cache_df = pd.concat([cache_df, *chunk_frames], ignore_index=True)
                save_sentiment_cache(cache_df, cache_path)

        if pbar is not None:
            pbar.close()

    stats = {
        "total_candidate_reviews": int(total_candidates),
        "already_cached": int(already_cached),
        "total_uncached_before_cap": int(total_uncached),
        "newly_scored": int(newly_scored),
        "cache_total_rows": int(len(cache_df)),
    }
    return cache_df, stats


def compute_rdss_for_snapshot(
    listings_df: pd.DataFrame,
    reviews_scored_df: pd.DataFrame,
    snapshot_date: str | pd.Timestamp,
    half_life_days: float = 90.0,
    prior_strength: float = 5.0,
    holdout_boroughs: list[str] | None = None,
) -> pd.DataFrame:
    """Compute strictly as-of-t Recency-Decayed Sentiment State (RDSS) for one snapshot.

    Formula:
        w_k^(t)      = exp(-ln(2) * (t - tau_k) / half_life_days)   for tau_k <= t
        W_i^(t)      = sum_k w_k^(t)
        r_bar_i^(t)  = (sum_k w_k^(t) * r_k) / W_i^(t)
        lambda_i^(t) = W_i^(t) / (W_i^(t) + prior_strength)
        s_i^(t)      = lambda_i^(t) * r_bar_i^(t) + (1 - lambda_i^(t)) * mu_{borough, type}^(t)
    """
    if half_life_days <= 0:
        raise ValueError("half_life_days must be > 0")
    if prior_strength <= 0:
        raise ValueError("prior_strength must be > 0")

    snap_ts = pd.Timestamp(snapshot_date)
    holdout_set = set(holdout_boroughs or [])

    base = listings_df[["listing_id", "neighbourhood_cleansed", "room_type"]].drop_duplicates(
        subset=["listing_id"]
    ).copy()
    base["snapshot_date"] = snap_ts.date()

    if len(reviews_scored_df) > 0:
        rev = reviews_scored_df[
            ["listing_id", "review_date", "sentiment_score"]
        ].dropna(subset=["listing_id", "review_date", "sentiment_score"]).copy()
        rev["review_date"] = pd.to_datetime(rev["review_date"])

        # ZERO DATA LEAKAGE ENFORCEMENT: strictly exclude any review with date > snapshot_date
        rev = rev[rev["review_date"] <= snap_ts].copy()
        assert (rev["review_date"] <= snap_ts).all(), "Leakage detected: future review included!"
    else:
        rev = pd.DataFrame(columns=["listing_id", "review_date", "sentiment_score"])

    if len(rev) > 0:
        delta_days = (snap_ts - rev["review_date"]).dt.days.astype(np.float64)
        assert (delta_days >= 0).all(), "Negative review age detected!"

        decay_rate = math.log(2.0) / float(half_life_days)
        rev["weight"] = np.exp(-decay_rate * delta_days)
        rev["weighted_sentiment"] = rev["weight"] * rev["sentiment_score"].astype(np.float64)
        rev["delta_days"] = delta_days

        agg = (
            rev.groupby("listing_id", as_index=False)
            .agg(
                rdss_eff_mass=("weight", "sum"),
                _weighted_sum=("weighted_sentiment", "sum"),
                rdss_review_count_asof_t=("sentiment_score", "count"),
                rdss_days_since_last_review=("delta_days", "min"),
            )
        )
        agg["rdss_raw_mean"] = np.where(
            agg["rdss_eff_mass"] > 0.0,
            agg["_weighted_sum"] / agg["rdss_eff_mass"],
            0.0,
        )
        agg = agg.drop(columns=["_weighted_sum"])
    else:
        agg = pd.DataFrame(
            columns=[
                "listing_id",
                "rdss_eff_mass",
                "rdss_review_count_asof_t",
                "rdss_days_since_last_review",
                "rdss_raw_mean",
            ]
        )

    merged = base.merge(agg, on="listing_id", how="left")
    merged["rdss_eff_mass"] = merged["rdss_eff_mass"].fillna(0.0).astype(np.float64)
    merged["rdss_raw_mean"] = merged["rdss_raw_mean"].fillna(0.0).astype(np.float64)
    merged["rdss_review_count_asof_t"] = (
        merged["rdss_review_count_asof_t"].fillna(0).astype(np.int32)
    )

    # Strictly as-of-t hierarchical prior mu_{borough, room_type}^(t)
    # Weighted by effective decayed mass so active recent reviews anchor the prior.
    merged["_w_num"] = merged["rdss_eff_mass"] * merged["rdss_raw_mean"]

    # Level 1: (borough, room_type) prior
    br_stats = (
        merged.groupby(["neighbourhood_cleansed", "room_type"], as_index=False)
        .agg(_br_num=("_w_num", "sum"), _br_den=("rdss_eff_mass", "sum"))
    )
    br_stats["_prior_br"] = np.where(
        br_stats["_br_den"] > 0.0, br_stats["_br_num"] / br_stats["_br_den"], np.nan
    )

    # Level 2: borough prior
    b_stats = (
        merged.groupby("neighbourhood_cleansed", as_index=False)
        .agg(_b_num=("_w_num", "sum"), _b_den=("rdss_eff_mass", "sum"))
    )
    b_stats["_prior_b"] = np.where(
        b_stats["_b_den"] > 0.0, b_stats["_b_num"] / b_stats["_b_den"], np.nan
    )

    # Level 3: global fallback prior computed strictly on non-holdout boroughs
    non_holdout = merged[~merged["neighbourhood_cleansed"].isin(holdout_set)]
    global_den = float(non_holdout["rdss_eff_mass"].sum())
    global_prior = (
        float(non_holdout["_w_num"].sum() / global_den) if global_den > 0.0 else 0.0
    )

    merged = merged.merge(
        br_stats[["neighbourhood_cleansed", "room_type", "_prior_br"]],
        on=["neighbourhood_cleansed", "room_type"],
        how="left",
    ).merge(
        b_stats[["neighbourhood_cleansed", "_prior_b"]],
        on="neighbourhood_cleansed",
        how="left",
    )

    merged["rdss_prior"] = (
        merged["_prior_br"].combine_first(merged["_prior_b"]).fillna(global_prior)
    )

    # Empirical Bayes shrinkage: lambda -> 0 when reviews are sparse or stale
    merged["rdss_lambda"] = merged["rdss_eff_mass"] / (
        merged["rdss_eff_mass"] + float(prior_strength)
    )
    merged["rdss_score"] = (
        merged["rdss_lambda"] * merged["rdss_raw_mean"]
        + (1.0 - merged["rdss_lambda"]) * merged["rdss_prior"]
    )

    # Defensive invariants
    assert merged["rdss_score"].notna().all(), "NaN found in rdss_score!"
    assert ((merged["rdss_lambda"] >= 0.0) & (merged["rdss_lambda"] <= 1.0)).all()
    assert ((merged["rdss_score"] >= -1.0001) & (merged["rdss_score"] <= 1.0001)).all()
    merged["rdss_score"] = merged["rdss_score"].clip(-1.0, 1.0)

    out_cols = [
        "snapshot_date",
        "listing_id",
        "rdss_score",
        "rdss_raw_mean",
        "rdss_eff_mass",
        "rdss_lambda",
        "rdss_prior",
        "rdss_review_count_asof_t",
        "rdss_days_since_last_review",
    ]
    return merged[out_cols].reset_index(drop=True)


def _extract_candidate_reviews_duckdb(
    bronze_dir: Path,
    panel_df: pd.DataFrame,
    max_review_age_days: int,
    max_reviews_per_listing: int,
) -> pd.DataFrame:
    """Use DuckDB to pull strictly as-of-t recent reviews for active Silver listings."""
    conn = get_duckdb_connection()
    frames: list[pd.DataFrame] = []
    try:
        snapshot_dates = sorted(panel_df["snapshot_date"].astype(str).unique().tolist())
        for snap_date in snapshot_dates:
            rev_pq = bronze_dir / "reviews" / f"snapshot_date={snap_date}" / "data.parquet"
            if not rev_pq.exists():
                continue
            active_ids = panel_df.loc[
                panel_df["snapshot_date"].astype(str) == snap_date, ["listing_id"]
            ].drop_duplicates()
            conn.register("active_listings", active_ids)
            escaped = str(rev_pq).replace("'", "''")
            query = f"""
                WITH filtered AS (
                    SELECT
                        CAST(r.id AS BIGINT) AS review_id,
                        CAST(r.listing_id AS BIGINT) AS listing_id,
                        CAST(r.date AS DATE) AS review_date,
                        CAST(r.comments AS VARCHAR) AS comments,
                        ROW_NUMBER() OVER (
                            PARTITION BY r.listing_id
                            ORDER BY r.date DESC, r.id DESC
                        ) AS rn
                    FROM read_parquet('{escaped}') r
                    INNER JOIN active_listings a
                        ON CAST(r.listing_id AS BIGINT) = a.listing_id
                    WHERE CAST(r.date AS DATE) <= DATE '{snap_date}'
                      AND CAST(r.date AS DATE) >= DATE '{snap_date}' - INTERVAL {int(max_review_age_days)} DAY
                      AND r.comments IS NOT NULL
                      AND LENGTH(TRIM(CAST(r.comments AS VARCHAR))) > 0
                )
                SELECT
                    CAST('{snap_date}' AS DATE) AS snapshot_date,
                    review_id,
                    listing_id,
                    review_date,
                    comments
                FROM filtered
                WHERE rn <= {int(max_reviews_per_listing)}
            """
            df_snap = conn.execute(query).df()
            frames.append(df_snap)
    finally:
        conn.close()

    if not frames:
        return pd.DataFrame(
            columns=["snapshot_date", "review_id", "listing_id", "review_date", "comments"]
        )
    return pd.concat(frames, ignore_index=True)


def run_rdss_pipeline(
    pipeline_config_path: str | Path,
    model_config_path: str | Path,
    max_new_reviews: int | None = None,
    skip_inference: bool = False,
) -> dict[str, Any]:
    """Run review_id-cached RoBERTa scoring + strictly as-of-t RDSS computation."""
    t0 = time.perf_counter()
    pipeline_cfg = load_yaml(pipeline_config_path)
    model_cfg = load_yaml(model_config_path)
    set_global_seed(int(pipeline_cfg.get("project", {}).get("seed", 42)))

    paths_cfg = pipeline_cfg.get("paths", {})
    bronze_dir = Path(paths_cfg.get("bronze_dir", "data/bronze"))
    silver_dir = Path(paths_cfg.get("silver_dir", "data/silver"))
    holdout_boroughs = pipeline_cfg.get("splits", {}).get("zero_shot_holdout_boroughs", [])

    rdss_cfg = model_cfg.get("rdss", {})
    model_name = rdss_cfg.get("model_name", "cardiffnlp/twitter-roberta-base-sentiment-latest")
    batch_size = int(rdss_cfg.get("batch_size", 64))
    max_length = int(rdss_cfg.get("max_length", 192))
    device_pref = rdss_cfg.get("device", "auto")
    half_life_days = float(rdss_cfg.get("decay_half_life_days", 90.0))
    prior_strength = float(rdss_cfg.get("shrinkage_prior_strength", 5.0))
    max_review_age_days = int(rdss_cfg.get("max_review_age_days", 365))
    max_reviews_per_listing = int(rdss_cfg.get("max_reviews_per_listing", 10))
    checkpoint_every_n = int(rdss_cfg.get("checkpoint_every_n", 5000))
    cache_path = Path(rdss_cfg.get("cache_file", silver_dir / "review_sentiment_cache.parquet"))

    panel_path = silver_dir / "listings_panel.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Silver listings panel not found at {panel_path}. Run src.silver.clean_panel first."
        )
    panel_df = read_parquet_df(panel_path)

    print("=== Phase 2B: Cached RoBERTa Inference & RDSS Computation ===")
    candidates_df = _extract_candidate_reviews_duckdb(
        bronze_dir=bronze_dir,
        panel_df=panel_df,
        max_review_age_days=max_review_age_days,
        max_reviews_per_listing=max_reviews_per_listing,
    )
    print(
        f"Candidate reviews extracted (age <= {max_review_age_days}d, "
        f"top {max_reviews_per_listing}/listing): {len(candidates_df):,} snapshot-review rows "
        f"({candidates_df['review_id'].nunique():,} unique review_ids)"
    )

    if skip_inference:
        cache_df = load_sentiment_cache(cache_path)
        cache_stats = {
            "total_candidate_reviews": int(candidates_df["review_id"].nunique()),
            "already_cached": int(
                candidates_df["review_id"].isin(set(cache_df["review_id"])).sum()
            )
            if len(cache_df) > 0
            else 0,
            "total_uncached_before_cap": 0,
            "newly_scored": 0,
            "cache_total_rows": int(len(cache_df)),
        }
        print(f"Skipping transformer inference (--skip-inference); using {len(cache_df):,} cached rows.")
    else:
        existing_cache = load_sentiment_cache(cache_path)
        existing_ids = set(existing_cache["review_id"].tolist()) if len(existing_cache) > 0 else set()
        uncached_count = int((~candidates_df["review_id"].drop_duplicates().isin(existing_ids)).sum())

        if uncached_count == 0 or (max_new_reviews is not None and max_new_reviews == 0):
            cache_df = existing_cache
            cache_stats = {
                "total_candidate_reviews": int(candidates_df["review_id"].nunique()),
                "already_cached": int(candidates_df["review_id"].nunique() - uncached_count),
                "total_uncached_before_cap": uncached_count,
                "newly_scored": 0,
                "cache_total_rows": int(len(cache_df)),
            }
            print(
                f"No new reviews to score (cached={cache_stats['already_cached']:,}, "
                f"uncached={uncached_count:,})."
            )
        else:
            device = resolve_torch_device(device_pref)
            print(f"Loading frozen RoBERTa model '{model_name}' on device='{device}'...")
            scorer = RoBERTaSentimentScorer(
                model_name=model_name,
                device=device,
                max_length=max_length,
            )
            cache_df, cache_stats = score_uncached_reviews(
                reviews_to_consider=candidates_df,
                cache_path=cache_path,
                scorer_fn=scorer.score_batch,
                model_name=model_name,
                batch_size=batch_size,
                checkpoint_every_n=checkpoint_every_n,
                max_new_reviews=max_new_reviews,
                show_progress=True,
            )

    print(
        f"Sentiment cache stats: candidates={cache_stats['total_candidate_reviews']:,} | "
        f"cached={cache_stats['already_cached']:,} | "
        f"newly_scored={cache_stats['newly_scored']:,} | "
        f"total_cache={cache_stats['cache_total_rows']:,}"
    )

    # Join cached sentiment scores to per-snapshot candidate reviews and compute strictly as-of-t RDSS
    scored_candidates = candidates_df.merge(
        cache_df[["review_id", "sentiment_score"]], on="review_id", how="inner"
    )

    rdss_frames: list[pd.DataFrame] = []
    snap_audit: dict[str, Any] = {}
    for snap_date in sorted(panel_df["snapshot_date"].astype(str).unique().tolist()):
        sub_listings = panel_df[panel_df["snapshot_date"].astype(str) == snap_date]
        sub_reviews = scored_candidates[scored_candidates["snapshot_date"].astype(str) == snap_date]

        rdss_snap = compute_rdss_for_snapshot(
            listings_df=sub_listings,
            reviews_scored_df=sub_reviews,
            snapshot_date=snap_date,
            half_life_days=half_life_days,
            prior_strength=prior_strength,
            holdout_boroughs=holdout_boroughs,
        )
        rdss_frames.append(rdss_snap)

        pct_scored = float((rdss_snap["rdss_review_count_asof_t"] > 0).mean()) * 100.0
        snap_audit[snap_date] = {
            "listings": int(len(rdss_snap)),
            "pct_listings_with_scored_reviews": round(pct_scored, 2),
            "mean_rdss_score": round(float(rdss_snap["rdss_score"].mean()), 4),
            "std_rdss_score": round(float(rdss_snap["rdss_score"].std()), 4),
            "mean_lambda": round(float(rdss_snap["rdss_lambda"].mean()), 4),
        }
        print(
            f"  - {snap_date}: {len(rdss_snap):,} listings | "
            f"with_scored_reviews={pct_scored:.1f}% | "
            f"mean_rdss={snap_audit[snap_date]['mean_rdss_score']:.4f} | "
            f"mean_lambda={snap_audit[snap_date]['mean_lambda']:.4f}"
        )

    rdss_all = pd.concat(rdss_frames, ignore_index=True)
    rdss_path = write_parquet_df(rdss_all, silver_dir / "rdss_sentiment.parquet")

    audit = {
        "layer": "silver_rdss_sentiment",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model_name": model_name,
        "half_life_days": half_life_days,
        "prior_strength": prior_strength,
        "cache_path": str(cache_path),
        "rdss_path": str(rdss_path),
        "cache_stats": cache_stats,
        "snapshots": snap_audit,
    }
    with (silver_dir / "rdss_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    print(f"Saved RDSS states to {rdss_path} ({len(rdss_all):,} rows) in {audit['elapsed_sec']:.1f}s.")
    return audit


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2B: Cached RoBERTa Sentiment Inference & RDSS Computation"
    )
    parser.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument(
        "--max-new-reviews",
        type=int,
        default=None,
        help="Optional cap on newly scored reviews in this run (prioritizing most recent).",
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip RoBERTa inference and compute RDSS strictly from existing cache.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_rdss_pipeline(
        pipeline_config_path=args.pipeline_config,
        model_config_path=args.model_config,
        max_new_reviews=args.max_new_reviews,
        skip_inference=args.skip_inference,
    )


if __name__ == "__main__":
    main()
