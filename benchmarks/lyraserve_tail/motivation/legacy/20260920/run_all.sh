#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT=${1:-benchmark_results/4090/motivation_20260920}
PLAN=${2:-benchmarks/lyraserve_tail/motivation/plan.json}
SUPPLEMENT=${3:-benchmarks/lyraserve_tail/motivation/supplement.json}
PYTHON=${PYTHON:-.venv/bin/python}
mkdir -p "$ROOT"
exec 9>"$ROOT/gpu.lock"
if ! flock -n 9; then
  echo "This result directory already has a running experiment: $ROOT" >&2
  exit 75
fi
"$PYTHON" benchmarks/lyraserve_tail/motivation/prepare.py --plan "$PLAN" --output "$ROOT"
"$PYTHON" -u benchmarks/lyraserve_tail/motivation/run.py --root "$ROOT"
if [[ "$SUPPLEMENT" != "-" ]]; then
  "$PYTHON" -u benchmarks/lyraserve_tail/motivation/run_supplement.py --root "$ROOT" --plan "$SUPPLEMENT"
fi
"$PYTHON" benchmarks/lyraserve_tail/motivation/analyze.py --root "$ROOT"
"$PYTHON" benchmarks/lyraserve_tail/motivation/burst_structure.py --root "$ROOT"
"$PYTHON" benchmarks/lyraserve_tail/motivation/phase_diagnostics.py --root "$ROOT"
"$PYTHON" benchmarks/lyraserve_tail/motivation/audit.py --root "$ROOT" --check-current-sources
