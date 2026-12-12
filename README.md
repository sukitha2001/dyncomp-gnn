# DynComp-GNN

**Conformalized Sentiment-Aware Evolving Graph Neural Networks for Inductive Short-Term Rental Price Forecasting**

Local-first Medallion Architecture (`Bronze → Silver → Gold`) built on **Parquet + DuckDB + Python + PyTorch Geometric + MLflow**, evaluated on historical London **InsideAirbnb** archives.

## Architecture Overview

- **Bronze (`src/bronze/`)**: Immutable CSV/CSV.GZ ingestion via DuckDB into partitioned Parquet with SHA256 manifests and Greater London data contracts.
- **Silver (`src/silver/`)**: Price/date normalization, zombie-listing filtering, booking-pressure proxies, `review_id`-cached RoBERTa sentiment inference, and strictly as-of-$t$ Recency-Decayed Sentiment State (RDSS).
- **Gold (`src/gold/`)**: Zero-leakage as-of-$t$ lag features, $t + \Delta$ targets, sparse Haversine `BallTree` Dynamic Competitive Affinity (DCA) PyG graphs, rolling-origin temporal splits, and zero-shot held-out London borough splits.
- **Modeling & Calibration (`src/models/`)**: Baseline ladder, inductive `GATv2`/`GraphSAGE` + `GRU` multi-quantile `DynComp-GNN` with `NeighborLoader`, and CQR + Adaptive Conformal Inference (ACI).
- **Evaluation (`src/eval/`)**: Global/Local Moran's I, Diebold-Mariano significance tests, 4-RQ ablations, and publication artifacts tracked in MLflow.

## Quick Start (Phase 0)

1. Create a virtual environment (Python 3.11 or 3.12 recommended for PyTorch Geometric):
   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install -U pip
   .venv/bin/pip install -e ".[all]"
   ```
2. Place 2–3 London InsideAirbnb snapshots in `data/raw/<YYYY-MM-DD>/`:
   ```text
   data/raw/2024-06-14/listings.csv.gz
   data/raw/2024-06-14/calendar.csv.gz
   data/raw/2024-06-14/reviews.csv.gz
   ```
   (Uncompressed `.csv` files are also supported.)
3. Run the Phase 0 verification checks:
   ```bash
   make env-check
   make raw-check
   ```
