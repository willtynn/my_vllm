# Mixed dynamic workloads

Only two evaluated workload families are maintained:

1. a contiguous window from Azure LLM Inference Trace 2023/Conversation;
2. a capacity-scaled trace derived from a contiguous BurstGPT window.

Both preserve mixed prompt/output lengths and dynamic arrival gaps. There are
no fixed short-only, long-only, steady, or hand-crafted workload regimes.

## Capacity scaling across GPUs and models

Regenerate a capacity profile whenever the GPU memory, model, tensor
parallelism, dtype, KV-cache sizing, model length, or batching settings change.
The calibration content must itself be a representative mixed JSONL trace:

```bash
.venv/bin/python benchmarks/lyraserve_tail/run_capacity_calibration.py \
  --config benchmarks/lyraserve_tail/f1_config.yaml \
  --calibration-trace data/representative_mixed.jsonl \
  --output-dir benchmark_results/calibration/qwen06b-gpu0
```

Calibration samples only the mixed request-length distribution and generates
its own offered-rate sweep. It writes `capacity_profile.json`, including the
measured saturation output-token throughput and the exact model, hardware, and
engine configuration. QPS points, request count, warm-up, repetitions, and seed
come from the `calibration` section of the same configuration. Calibration is
also serial and skips valid results already present in its output directory.

## Azure Conversation workload

```bash
.venv/bin/python benchmarks/lyraserve_tail/setup_admission_z_workloads.py \
  --capacity-profile benchmark_results/calibration/qwen06b-gpu0/capacity_profile.json \
  --requests 3000 \
  --warmup-requests 300 \
  --load-factor 0.9 \
  --output-dir benchmark_results/workloads/azure_conversation
```

The script downloads and validates the pinned official source, selects one
contiguous mixed window, and uniformly scales only its time axis. Repeat
`--load-factor` to produce more than one mean load point from the identical
request stream. Local bursts and relative arrival gaps remain intact.

## BurstGPT-derived workload

```bash
.venv/bin/python benchmarks/lyraserve_tail/convert_burstgpt_trace.py \
  data/BurstGPT_without_fails_1.csv \
  benchmark_results/workloads/burstgpt/burstgpt_rho0p9.jsonl \
  --capacity-profile benchmark_results/calibration/qwen06b-gpu0/capacity_profile.json \
  --load-factor 0.9 \
  --max-requests 3000
```

This keeps a contiguous, mixed BurstGPT request stream and its dynamic arrival
shape. Capacity scaling changes one global arrival-rate multiplier; it does not
split or reconstruct special request classes.

For either family:

```text
target mean output tokens/s = load factor × measured saturation output tokens/s
```

The request count controls experiment duration, while the capacity profile and
load factor control offered intensity. Never reuse a profile after materially
changing the GPU/model/engine configuration.
