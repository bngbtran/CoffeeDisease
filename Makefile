.PHONY: help install install-all hooks lint format typecheck test check clean data-build data-manifest data-verify data-lock data-unlock data-add-bracol data-regroup proto train export-detector serve-vision serve-api serve up down benchmark field-test model-card

help:  ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Create .venv with base + dev dependencies
	uv sync

install-all:  ## Install every module's extras (heavy: torch, langgraph, ...)
	uv sync --all-extras

hooks:  ## Install git hooks (pre-commit + Conventional Commits check)
	uv run pre-commit install --install-hooks
	uv run pre-commit install --hook-type commit-msg

lint:  ## Lint with ruff
	uv run ruff check src tests

format:  ## Format with black + fix imports with ruff
	uv run ruff check --fix --select I src tests
	uv run black src tests

typecheck:  ## Type-check with mypy
	uv run mypy src

test:  ## Run tests with coverage
	uv run pytest

check: lint typecheck test  ## Run everything CI runs

clean:  ## Remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov

data-build:  ## Rebuild the merged dataset from the raw sources (needs raw data in ./raw, see dataset/PROVENANCE.md)
	uv run python -m data.build_dataset --raw raw --out dataset_build

data-manifest:  ## Rebuild dataset/manifest.csv.gz (only when the dataset intentionally changes)
	uv run python -m data.provenance build

data-verify:  ## Check local dataset/ against the committed manifest
	uv run python -m data.provenance verify

data-lock:  ## Mark dataset files read-only
	uv run python -m data.provenance lock

data-add-bracol:  ## Merge BRACOL into dataset/ (raw in raw/bracol, see dataset/PROVENANCE.md), then rebuild the manifest
	uv run python -m data.provenance unlock
	uv run python -m data.add_bracol --src raw/bracol/src/lara2018-master/classification/dataset
	uv run python -m data.provenance build
	uv run python -m data.provenance lock

data-regroup:  ## Merge near-duplicates pHash missed (ORB + RANSAC), re-split dataset/, then rebuild the manifest
	uv run python -m data.provenance unlock
	uv run python -m data.regroup
	uv run python -m data.provenance build
	uv run python -m data.provenance lock

data-unlock:  ## Remove the read-only flag from dataset files
	uv run python -m data.provenance unlock

# ---------------------------------------------------------------- MVP (runs with the active conda env, e.g. msa)
PY ?= python
RUN = PYTHONPATH=src $(PY)

proto:  ## Regenerate gRPC stubs from protos/vision.proto
	$(PY) scripts/gen_proto.py

train:  ## Train the vision model (MLflow -> mlflow.db, artifacts -> models/vision)
	$(RUN) -m vision.train

export-detector:  ## Export the leaf segmenter (YOLO11n-seg .pt, WEIGHTS=...) to ONNX -> models/segmenter
	$(RUN) scripts/export_leaf_segmenter.py --weights $(WEIGHTS)

benchmark:  ## Latency, abstention and OOD checks of the exported model -> reports/vision/benchmark.json
	$(RUN) scripts/benchmark_vision.py

field-test:  ## Score the model on the garden photos in datasets/field_test -> reports/vision/field_test.json
	$(RUN) -m vision.field_eval

model-card:  ## Regenerate docs/model-card.md from model_meta.json + benchmark.json
	$(PY) scripts/model_card.py

serve-vision:  ## Run the vision gRPC service on :50051
	$(RUN) -m vision.server

serve-api:  ## Run the API + web UI on http://localhost:8000 (in-process vision if VISION_GRPC_ADDR is empty)
	$(RUN) -m uvicorn api.main:app --host 0.0.0.0 --port 8000

serve: serve-api  ## Alias for serve-api

up:  ## docker compose: api + vision
	docker compose up --build -d

down:  ## Stop the docker compose stack
	docker compose down
