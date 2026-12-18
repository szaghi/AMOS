.PHONY: dev test lint fmt clean

VENV   := .venv
PYTHON := $(VENV)/bin/python
PIP    := $(VENV)/bin/pip

$(VENV)/bin/activate:
	python3 -m venv $(VENV)

## Install package in editable mode with dev extras
dev: $(VENV)/bin/activate
	$(PIP) install -e ".[dev]"

## Run test suite
test: dev
	$(VENV)/bin/pytest

## Check linting and formatting (no fixes)
lint: dev
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

## Auto-fix lint issues and apply formatting
fmt: dev
	$(VENV)/bin/ruff check --fix .
	$(VENV)/bin/ruff format .

## Remove build artifacts
clean:
	rm -rf dist/ build/ *.egg-info src/*.egg-info .pytest_cache .ruff_cache .coverage coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
