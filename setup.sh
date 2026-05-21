#!/usr/bin/env bash
set -euo pipefail

poetry install --with dev
poetry run python scripts/prepare_data.py
poetry run pytest
