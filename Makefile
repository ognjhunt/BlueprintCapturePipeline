# Developer workflow. CPU-only and no-spend: no target here starts a paid call.
# See docs/DEV_SETUP.md.

PYTHON ?= .venv/bin/python

.PHONY: help setup test test-collect

help:
	@echo "  make setup         - uv sync --extra dev"
	@echo "  make test          - the fast lane: slow and gpu tests are deselected"
	@echo "  make test-collect  - collect only; must report 0 collection errors"

setup:
	uv sync --extra dev

test:
	$(PYTHON) -m pytest tests/ -q

test-collect:
	$(PYTHON) -m pytest --collect-only -q tests/
