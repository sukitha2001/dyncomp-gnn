"""Unit tests for Phase 3C Dynamic Competitive Affinity (DCA) BallTree PyG graphs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.gold.dca_graph import (
    EDGE_FEATURE_NAMES_ASYM,
    build_pyg_snapshot_graph,
    compute_dca_edges_balltree,
)
from src.utils.leakage import LeakageError, assert_graph_integrity_and_isolation


def test_dca_weight_formula_and_asymmetric_sign() -> None:
    """Verify exact DCA weight formula and antisymmetry of directed competitive gaps."""
    # Two nearby Central London listings ~1 km apart
    lat = np.array([51.5074, 51.5164], dtype=np.float64)
    lon = np.array([-0.1278, -0.1278], dtype=np.float64)
    room_type = np.array(["Entire home/apt", "Private room"])
    accommodates = np.array([4.0, 2.0])
    rdss = np.array([0.8, 0.2])
    log_price = np.array([5.2, 4.5])
    rating = np.array([4.9, 4.4])

    sigma_d = 1.5
    gamma = 1.2
    cap_sigma = 2.0
    diff_room_w = 0.25

    edge_index, edge_attr, _ = compute_dca_edges_balltree(
        lat=lat,
        lon=lon,
        room_type=room_type,
        accommodates=accommodates,
        rdss_score=rdss,
        log_price_gbp=log_price,
        review_rating=rating,
        k_neighbors=5,
        max_radius_km=5.0,
        sigma_d_km=sigma_d,
        gamma=gamma,
        same_room_type_weight=1.0,
        diff_room_type_weight=diff_room_w,
        capacity_sigma=cap_sigma,
        include_asymmetric_edges=True,
    )

    # 2 nodes -> exactly 2 directed edges: (1 -> 0) and (0 -> 1), zero self-loops
    assert edge_index.shape == (2, 2)
    assert edge_attr.shape == (2, len(EDGE_FEATURE_NAMES_ASYM))
    assert not np.any(edge_index[0] == edge_index[1])

    # Analytical Haversine distance for 0.009 deg latitude
    d_km = math.radians(0.009) * 6371.0088
    expected_geo = math.exp(-(d_km ** 2) / (2.0 * sigma_d ** 2))
    expected_psi = diff_room_w * math.exp(-((4.0 - 2.0) ** 2) / (2.0 * cap_sigma ** 2))
    expected_sent = math.exp(-gamma * abs(0.8 - 0.2))
    expected_w = expected_geo * expected_psi * expected_sent

    # Find edge 1 -> 0 (neighbor 1 sending signal to target 0) and edge 0 -> 1
    e_1_to_0 = np.where((edge_index[0] == 1) & (edge_index[1] == 0))[0][0]
    e_0_to_1 = np.where((edge_index[0] == 0) & (edge_index[1] == 1))[0][0]

    assert math.isclose(edge_attr[e_1_to_0, 0], expected_w, rel_tol=1e-4)
    assert math.isclose(edge_attr[e_0_to_1, 0], expected_w, rel_tol=1e-4)

    # Asymmetric gaps: j -> i has s_j - s_i, so 1->0 has (0.2 - 0.8) = -0.6 and 0->1 has +0.6
    assert math.isclose(edge_attr[e_1_to_0, 4], -0.6, abs_tol=1e-5)
    assert math.isclose(edge_attr[e_0_to_1, 4], +0.6, abs_tol=1e-5)
    assert math.isclose(edge_attr[e_1_to_0, 5], -edge_attr[e_0_to_1, 5], abs_tol=1e-5)
    assert math.isclose(edge_attr[e_1_to_0, 6], -edge_attr[e_0_to_1, 6], abs_tol=1e-5)


def test_dynamic_edge_rewiring_responds_to_rdss_shift() -> None:
    """When sentiment shifts across time, w_dca rewires while geo_kernel stays constant."""
    lat = np.array([51.50, 51.505, 51.51])
    lon = np.array([-0.10, -0.10, -0.10])
    room_type = np.array(["Entire home/apt"] * 3)
    accommodates = np.array([2.0, 2.0, 2.0])
    log_price = np.array([5.0, 5.0, 5.0])
    rating = np.array([4.8, 4.8, 4.8])

    _, attr_t0, _ = compute_dca_edges_balltree(
        lat, lon, room_type, accommodates, np.array([0.8, 0.8, 0.8]), log_price, rating, k_neighbors=2
    )
    _, attr_t1, _ = compute_dca_edges_balltree(
        lat, lon, room_type, accommodates, np.array([0.8, -0.7, 0.8]), log_price, rating, k_neighbors=2
    )

    # Geographic kernel (col 1) is unchanged
    np.testing.assert_allclose(attr_t0[:, 1], attr_t1[:, 1], rtol=1e-6)
    # Full DCA weight (col 0) strictly drops where sentiment diverged
    assert float(attr_t1[:, 0].mean()) < float(attr_t0[:, 0].mean())


def test_indomain_graph_rejects_holdout_borough_nodes() -> None:
    """In-domain training graph construction must fail if hold-out boroughs are present."""
    df = pd.DataFrame(
        {
            "listing_id": [1, 2, 3],
            "neighbourhood_cleansed": ["Westminster", "Camden", "Hackney"],
            "latitude": [51.50, 51.53, 51.54],
            "longitude": [-0.12, -0.14, -0.05],
            "room_type": ["Entire home/apt"] * 3,
            "accommodates": [2.0, 2.0, 2.0],
            "rdss_score": [0.5, 0.4, 0.6],
            "log_price_gbp": [5.0, 5.1, 4.9],
            "review_scores_rating": [4.8, 4.7, 4.9],
            "target_log_price_gbp": [5.05, 5.15, 4.95],
            "target_price_gbp": [155.0, 171.0, 140.0],
            "has_target": [True, True, True],
            "scaled__f1": [0.1, 0.2, 0.3],
        }
    )
    with pytest.raises(LeakageError):
        build_pyg_snapshot_graph(
            snap_df=df,
            scaled_feature_cols=["scaled__f1"],
            raw_feature_cols=["f1"],
            dca_cfg={"k_neighbors": 2},
            snapshot_date="2026-03-21",
            graph_scope="indomain",
            holdout_boroughs=["Camden"],
        )


def test_pyg_graph_works_with_neighbor_loader() -> None:
    """Confirm serialized PyG Data object works cleanly with mini-batch NeighborLoader."""
    from src.gold.dca_graph import make_neighbor_loader

    n = 20
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "listing_id": np.arange(1, n + 1),
            "neighbourhood_cleansed": ["Westminster"] * n,
            "latitude": 51.50 + rng.normal(0, 0.01, size=n),
            "longitude": -0.12 + rng.normal(0, 0.01, size=n),
            "room_type": ["Entire home/apt"] * n,
            "accommodates": np.full(n, 2.0),
            "rdss_score": rng.uniform(-0.5, 0.9, size=n),
            "log_price_gbp": rng.uniform(4.2, 5.8, size=n),
            "review_scores_rating": np.full(n, 4.8),
            "target_log_price_gbp": rng.uniform(4.2, 5.8, size=n),
            "target_price_gbp": rng.uniform(70.0, 300.0, size=n),
            "has_target": [True] * n,
            "scaled__f1": rng.normal(size=n).astype(np.float32),
            "scaled__f2": rng.normal(size=n).astype(np.float32),
        }
    )

    data, meta = build_pyg_snapshot_graph(
        snap_df=df,
        scaled_feature_cols=["scaled__f1", "scaled__f2"],
        raw_feature_cols=["f1", "f2"],
        dca_cfg={"k_neighbors": 5, "max_radius_km": 5.0},
        snapshot_date="2026-03-21",
        graph_scope="indomain",
        holdout_boroughs=["Camden"],
        split_roles_map={i: "train" for i in range(1, n + 1)},
    )
    assert meta["num_nodes"] == n
    assert_graph_integrity_and_isolation(
        data.edge_index.numpy(), data.edge_attr.numpy(), n, require_no_holdout_nodes=False
    )

    loader = make_neighbor_loader(
        data,
        num_neighbors=[5, 3],
        input_nodes=data.train_mask,
        batch_size=8,
        shuffle=False,
    )
    batches = list(loader)
    assert len(batches) == 3  # ceil(20 / 8)
    assert batches[0].batch_size == 8
    assert batches[0].x.shape[1] == 2
    assert batches[0].edge_attr.shape[1] == len(EDGE_FEATURE_NAMES_ASYM)
    # Seed target nodes occupy [0 .. batch_size - 1]
    assert batches[0].listing_id[:8].tolist() == list(range(1, 9))
