# Neural SDE Research - Makefile
# ==============================

.PHONY: help install dev test lint format typecheck validate clean

# Default target
help:
	@echo "Neural SDE Research - Available Commands"
	@echo "========================================"
	@echo ""
	@echo "  install     Install production dependencies"
	@echo "  dev         Install development dependencies"
	@echo "  test        Run test suite"
	@echo "  test-cov    Run tests with coverage"
	@echo "  lint        Run linter (ruff)"
	@echo "  format      Format code (ruff)"
	@echo "  typecheck   Run type checker (mypy)"
	@echo "  validate    Run full validation suite"
	@echo "  clean       Clean build artifacts"
	@echo ""

# Installation
install:
	pip install -e .

dev:
	pip install -e ".[dev]"

# Testing
test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html

test-stochastic:
	pytest tests/ -m stochastic -v

test-numerical:
	pytest tests/ -m numerical -v

test-fast:
	pytest tests/ -v -x -m "not slow"

# Code Quality
lint:
	ruff check src/ tests/

lint-fix:
	ruff check src/ tests/ --fix

format:
	ruff format src/ tests/

format-check:
	ruff format --check src/ tests/

typecheck:
	mypy src/ --ignore-missing-imports

# Full Validation
validate: lint typecheck test
	@echo "✅ All validation checks passed!"

validate-full: lint format-check typecheck test-cov
	@echo "✅ Full validation suite passed!"

# Development
watch-test:
	pytest tests/ -v --watch

# Cleaning
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete

clean-jax:
	rm -rf .jax_cache/
	rm -rf jax_cache/

clean-all: clean clean-jax

# JAX Info
jax-info:
	python -c "import jax; print(f'Backend: {jax.default_backend()}'); print(f'Devices: {jax.devices()}')"

# Quick verification
verify:
	python -c "from src.config import settings; print(f'✅ Config loaded: {settings.project_name}')"
	python -c "from src.models.sde import NeuralSDE; print('✅ Models imported')"
	python -c "from src.market.cde import MarketCDE; print('✅ Market module imported')"
	python -c "from src.risk.constraints import ArbitrageFreeConstraint; print('✅ Risk module imported')"
	@echo "✅ All modules verified!"

