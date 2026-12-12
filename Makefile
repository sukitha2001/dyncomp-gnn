PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
CONFIG_PIPELINE ?= configs/pipeline.yaml
CONFIG_MODEL ?= configs/model.yaml

.PHONY: help env-check raw-check bronze silver gold train conformal eval test mlflow-ui

help:
	@echo "DynComp-GNN Pipeline Targets:"
	@echo "  make env-check   Verify Python env, directory layout, configs, MLflow, and raw snapshots"
	@echo "  make raw-check   Run DuckDB smoke check on data/raw/<YYYY-MM-DD>/ snapshots"
	@echo "  make bronze      [Phase 1] Ingest raw InsideAirbnb CSVs to Bronze Parquet + manifests"
	@echo "  make silver      [Phase 2] Clean panel, filter zombies, compute cached RoBERTa + RDSS"
	@echo "  make gold        [Phase 3] Build leak-free features, DCA PyG graphs, and splits"
	@echo "  make train       [Phase 4] Train baselines and DynComp-GNN with MLflow tracking"
	@echo "  make conformal   [Phase 5] Calibrate prediction intervals via CQR + ACI"
	@echo "  make eval        [Phase 6] Run 4-RQ evaluation suite, DM tests, and ablations"
	@echo "  make test        Run pytest unit tests"
	@echo "  make mlflow-ui   Launch local MLflow tracking UI"

env-check:
	$(PYTHON) -m src.utils.io env-check --pipeline-config $(CONFIG_PIPELINE) --model-config $(CONFIG_MODEL)

raw-check:
	$(PYTHON) -m src.utils.io raw-check --pipeline-config $(CONFIG_PIPELINE)

bronze:
	$(PYTHON) -m src.bronze.ingest --config $(CONFIG_PIPELINE)

RDSS_ARGS ?=

silver:
	$(PYTHON) -m src.silver.clean_panel --config $(CONFIG_PIPELINE)
	$(PYTHON) -m src.silver.rdss_sentiment --pipeline-config $(CONFIG_PIPELINE) --model-config $(CONFIG_MODEL) $(RDSS_ARGS)
	$(PYTHON) -m src.eval.spatial_diag --pipeline-config $(CONFIG_PIPELINE) --model-config $(CONFIG_MODEL)

gold:
	$(PYTHON) -m src.gold.splits --config $(CONFIG_PIPELINE)
	$(PYTHON) -m src.gold.features --config $(CONFIG_PIPELINE)
	$(PYTHON) -m src.gold.dca_graph --pipeline-config $(CONFIG_PIPELINE) --model-config $(CONFIG_MODEL)

TRAIN_ARGS ?=

train:
	OMP_NUM_THREADS=1 $(PYTHON) -m src.models.baselines --pipeline-config $(CONFIG_PIPELINE) --model-config $(CONFIG_MODEL) $(TRAIN_ARGS)
	OMP_NUM_THREADS=1 $(PYTHON) -m src.models.dyncomp_gnn --pipeline-config $(CONFIG_PIPELINE) --model-config $(CONFIG_MODEL) $(TRAIN_ARGS)

conformal:
	$(PYTHON) -m src.models.conformal_aci --pipeline-config $(CONFIG_PIPELINE) --model-config $(CONFIG_MODEL)

EVAL_ARGS ?=

eval:
	OMP_NUM_THREADS=1 $(PYTHON) -m src.eval.ablations --pipeline-config $(CONFIG_PIPELINE) --model-config $(CONFIG_MODEL) $(EVAL_ARGS)

test:
	$(PYTHON) -m pytest

mlflow-ui:
	$(PYTHON) -m mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
