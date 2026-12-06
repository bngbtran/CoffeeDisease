.PHONY: help install install-all hooks lint format typecheck test check clean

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
