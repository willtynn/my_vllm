#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../../.." && pwd)
source_csv=${BURSTGPT_SOURCE:-$repo_root/benchmark_results/admission_z/source/BurstGPT_without_fails_2.csv}
config=${1:-$script_dir/configs/burstgpt_workload.yaml}

cd "$repo_root"
exec .venv/bin/python benchmarks/lyraserve_tail/generate_burstgpt_workload.py \
  --config "$config" \
  --source-csv "$source_csv" \
  --output-dir benchmark_results/motivation/workloads
