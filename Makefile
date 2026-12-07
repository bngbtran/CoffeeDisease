.PHONY: help install install-all hooks lint format typecheck test check clean data-build data-manifest data-verify data-lock data-unlock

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

data-unlock:  ## Remove the read-only flag from dataset files
	uv run python -m data.provenance unlock
