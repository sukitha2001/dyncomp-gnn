"""Unit tests for Phase 2 RDSS sentiment, anti-leakage, shrinkage, and caching."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.silver.rdss_sentiment import (
    compute_rdss_for_snapshot,
    load_sentiment_cache,
    score_uncached_reviews,
)


def _sample_listings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "listing_id": [1, 2, 3, 4, 5],
            "neighbourhood_cleansed": [
                "Westminster",
                "Westminster",
                "Westminster",
                "Camden",
                "Hackney",
            ],
            "room_type": [
                "Entire home/apt",
                "Entire home/apt",
                "Entire home/apt",
                "Entire home/apt",
                "Private room",
            ],
        }
    )


def test_rdss_strict_anti_leakage_excludes_future_reviews() -> None:
    """Future reviews (review_date > t) must have ZERO effect on RDSS scores or priors."""
    listings = _sample_listings()
    snap_date = "2026-06-19"

    past_reviews = pd.DataFrame(
        {
            "listing_id": [1, 1, 2],
            "review_date": ["2026-06-19", "2026-05-20", "2026-06-01"],
            "sentiment_score": [0.8, 0.4, 0.6],
        }
    )
    future_reviews = pd.DataFrame(
        {
            "listing_id": [1, 2, 3, 4],
            "review_date": ["2026-06-20", "2026-07-01", "2026-08-15", "2026-06-21"],
            "sentiment_score": [-1.0, -1.0, -1.0, 1.0],
        }
    )

    rdss_past_only = compute_rdss_for_snapshot(
        listings_df=listings,
        reviews_scored_df=past_reviews,
        snapshot_date=snap_date,
        half_life_days=90.0,
        prior_strength=5.0,
        holdout_boroughs=["Camden"],
    )
    rdss_with_future = compute_rdss_for_snapshot(
        listings_df=listings,
        reviews_scored_df=pd.concat([past_reviews, future_reviews], ignore_index=True),
        snapshot_date=snap_date,
        half_life_days=90.0,
        prior_strength=5.0,
        holdout_boroughs=["Camden"],
    )

    pd.testing.assert_frame_equal(rdss_past_only, rdss_with_future)


def test_rdss_exponential_recency_decay_exact() -> None:
    """Verify exact exponential half-life weighting and shrinkage formula."""
    listings = pd.DataFrame(
        {
            "listing_id": [10],
            "neighbourhood_cleansed": ["Westminster"],
            "room_type": ["Entire home/apt"],
        }
    )
    snap_date = "2026-06-19"
    # Review 1: 0 days old -> weight = 1.0, score = +1.0
    # Review 2: 90 days old (= 1 half-life) -> weight = 0.5, score = -0.2
    reviews = pd.DataFrame(
        {
            "listing_id": [10, 10],
            "review_date": ["2026-06-19", "2026-03-21"],
            "sentiment_score": [1.0, -0.2],
        }
    )

    res = compute_rdss_for_snapshot(
        listings_df=listings,
        reviews_scored_df=reviews,
        snapshot_date=snap_date,
        half_life_days=90.0,
        prior_strength=5.0,
    )
    row = res.iloc[0]

    expected_mass = 1.0 + 0.5
    expected_raw_mean = (1.0 * 1.0 + 0.5 * (-0.2)) / expected_mass
    expected_lambda = expected_mass / (expected_mass + 5.0)

    assert math.isclose(row["rdss_eff_mass"], expected_mass, rel_tol=1e-6)
    assert math.isclose(row["rdss_raw_mean"], expected_raw_mean, rel_tol=1e-6)
    assert math.isclose(row["rdss_lambda"], expected_lambda, rel_tol=1e-6)
    # Single listing -> prior equals its own raw mean, so shrunk score equals raw mean
    assert math.isclose(row["rdss_score"], expected_raw_mean, rel_tol=1e-6)
    assert row["rdss_review_count_asof_t"] == 2
    assert row["rdss_days_since_last_review"] == 0.0


def test_rdss_shrinkage_for_unreviewed_and_stale_listings() -> None:
    """Zero-review listings get exact prior (lambda=0); stale reviews shrink toward prior."""
    listings = pd.DataFrame(
        {
            "listing_id": [1, 2, 3],
            "neighbourhood_cleansed": ["Westminster", "Westminster", "Westminster"],
            "room_type": ["Entire home/apt", "Entire home/apt", "Entire home/apt"],
        }
    )
    snap_date = "2026-06-19"
    # Listing 1: 20 fresh reviews today at +0.8 (dominates prior & has high lambda)
    # Listing 2: 1 very stale review (900 days = 10 half-lives ago) at -1.0 -> lambda ~ 0
    # Listing 3: 0 reviews -> lambda == 0, score == exact prior
    reviews = pd.DataFrame(
        {
            "listing_id": [1] * 20 + [2],
            "review_date": ["2026-06-19"] * 20 + ["2024-01-01"],
            "sentiment_score": [0.8] * 20 + [-1.0],
        }
    )

    res = compute_rdss_for_snapshot(
        listings_df=listings,
        reviews_scored_df=reviews,
        snapshot_date=snap_date,
        half_life_days=90.0,
        prior_strength=5.0,
    ).set_index("listing_id")

    # Listing 1: lambda = 20 / (20 + 5) = 0.8
    assert math.isclose(res.loc[1, "rdss_lambda"], 0.8, rel_tol=1e-6)
    # Listing 3 (no reviews): lambda == 0, exact prior
    assert res.loc[3, "rdss_lambda"] == 0.0
    assert math.isclose(res.loc[3, "rdss_score"], res.loc[3, "rdss_prior"], rel_tol=1e-9)
    # Listing 2 (stale review): tiny lambda, shrunk very close to Westminster prior (> 0.75)
    assert res.loc[2, "rdss_lambda"] < 0.001
    assert res.loc[2, "rdss_score"] > 0.75


def test_rdss_global_fallback_prior_isolates_holdout_boroughs() -> None:
    """Global fallback prior for unseen groups must not leak sentiment from hold-out boroughs."""
    listings = pd.DataFrame(
        {
            "listing_id": [1, 2, 3],
            "neighbourhood_cleansed": ["Westminster", "Camden", "Hackney"],
            "room_type": ["Entire home/apt", "Entire home/apt", "Private room"],
        }
    )
    # Westminster (train) has +0.5; Camden (holdout) has -1.0; Hackney has 0 reviews (uses global fallback)
    reviews = pd.DataFrame(
        {
            "listing_id": [1, 2],
            "review_date": ["2026-06-19", "2026-06-19"],
            "sentiment_score": [0.5, -1.0],
        }
    )

    res = compute_rdss_for_snapshot(
        listings_df=listings,
        reviews_scored_df=reviews,
        snapshot_date="2026-06-19",
        half_life_days=90.0,
        prior_strength=5.0,
        holdout_boroughs=["Camden"],
    ).set_index("listing_id")

    # Hackney must receive Westminster's +0.5 global fallback, completely uncontaminated by Camden's -1.0
    assert math.isclose(res.loc[3, "rdss_prior"], 0.5, rel_tol=1e-6)
    assert math.isclose(res.loc[3, "rdss_score"], 0.5, rel_tol=1e-6)


def test_sentiment_cache_never_rescores_existing_review_ids(tmp_path: Path) -> None:
    """Verify review_id Parquet caching skips already-scored reviews across runs."""
    cache_path = tmp_path / "review_sentiment_cache.parquet"
    calls: list[list[str]] = []

    def fake_scorer(texts: list[str]):
        calls.append(list(texts))
        n = len(texts)
        polarity = np.full(n, 0.5, dtype=np.float32)
        p_neg = np.full(n, 0.1, dtype=np.float32)
        p_neu = np.full(n, 0.3, dtype=np.float32)
        p_pos = np.full(n, 0.6, dtype=np.float32)
        return polarity, p_neg, p_neu, p_pos

    batch1 = pd.DataFrame(
        {
            "review_id": [101, 102, 103],
            "review_date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"]),
            "comments": ["Great flat!", "Very clean", "Lovely host"],
        }
    )
    _, stats1 = score_uncached_reviews(
        reviews_to_consider=batch1,
        cache_path=cache_path,
        scorer_fn=fake_scorer,
        model_name="mock-roberta",
        batch_size=2,
        checkpoint_every_n=2,
        show_progress=False,
    )
    assert stats1["newly_scored"] == 3
    assert stats1["already_cached"] == 0
    assert len(load_sentiment_cache(cache_path)) == 3

    # Second run: 101, 102, 103 are cached; only 104 is new!
    calls.clear()
    batch2 = pd.DataFrame(
        {
            "review_id": [101, 102, 103, 104],
            "review_date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]),
            "comments": ["Great flat!", "Very clean", "Lovely host", "Noisy street"],
        }
    )
    _, stats2 = score_uncached_reviews(
        reviews_to_consider=batch2,
        cache_path=cache_path,
        scorer_fn=fake_scorer,
        model_name="mock-roberta",
        batch_size=2,
        checkpoint_every_n=2,
        show_progress=False,
    )
    assert stats2["already_cached"] == 3
    assert stats2["newly_scored"] == 1
    assert calls == [["Noisy street"]]
    assert len(load_sentiment_cache(cache_path)) == 4


def test_rdss_invalid_hyperparams_raise() -> None:
    listings = _sample_listings()
    reviews = pd.DataFrame(columns=["listing_id", "review_date", "sentiment_score"])
    with pytest.raises(ValueError):
        compute_rdss_for_snapshot(listings, reviews, "2026-06-19", half_life_days=0.0)
    with pytest.raises(ValueError):
        compute_rdss_for_snapshot(listings, reviews, "2026-06-19", prior_strength=-1.0)
