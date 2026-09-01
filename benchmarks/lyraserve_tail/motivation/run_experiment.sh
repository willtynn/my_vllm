#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../../.." && pwd)
export HF_HUB_OFFLINE=1

cd "$repo_root"
if (($#)); then
  scales=("$@")
else
  scales=(32 40 48 56 64 72)
fi

for scale in "${scales[@]}"; do
  trace=$repo_root/benchmark_results/motivation/workloads/burstgpt_gpt4_start0_n1200_scale${scale}.jsonl
  if [[ ! -f "$trace" ]]; then
    echo "Missing workload: $trace" >&2
    exit 1
  fi
  trace_label=$(basename -- "$trace" .jsonl)
  echo "[scale $scale] trace=$trace_label"
  .venv/bin/python benchmarks/lyraserve_tail/run_f1_baselines.py \
    --config benchmarks/lyraserve_tail/motivation/configs/experiment.yaml \
    --treatment default_fcfs \
    --trace "$trace_label=$trace" \
    --output-dir "benchmark_results/motivation/results_scale${scale}"

  for threshold in 07 08 09; do
    .venv/bin/python benchmarks/lyraserve_tail/run_f1_baselines.py \
      --config benchmarks/lyraserve_tail/motivation/configs/experiment.yaml \
      --treatment "fixed_admission_${threshold}" \
      --trace "$trace_label=$trace" \
      --output-dir "benchmark_results/motivation/results_fixed${threshold}_scale${scale}"
  done
done
