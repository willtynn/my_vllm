#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON=${PYTHON:-.venv/bin/python}
exec "$PYTHON" -u benchmarks/lyraserve_tail/motivation/experiment.py all "$@"
