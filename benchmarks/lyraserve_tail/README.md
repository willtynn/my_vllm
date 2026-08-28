# LyraServe-Tail F1 experiment

This directory currently maintains one experiment: F1 compares the registered
scheduler baselines on identical timed request traces. Other experiment and
ablation entry points have been removed and will be redesigned separately.

`experiment_runner.py` performs exactly one run: start a fresh vLLM server,
replay one JSONL trace with one treatment, stop the server, and publish one
result. `run_f1_baselines.py` expands treatments and repetitions serially and
aggregates completed results into `manifest.json`.

## Workloads

Only mixed dynamic workloads are maintained: Azure Conversation and a trace
derived from BurstGPT. Both preserve mixed request lengths and dynamic arrival
shape. A capacity profile scales offered load for each GPU/model configuration.

```bash
.venv/bin/python benchmarks/lyraserve_tail/setup_admission_z_workloads.py \
  --capacity-profile benchmark_results/calibration/current/capacity_profile.json \
  --load-factor 0.9 \
  --output-dir benchmark_results/workloads/azure_conversation
```

`convert_azure_llm_trace.py` is the lower-level Azure converter.
`convert_burstgpt_trace.py` builds the BurstGPT-derived workload.
`run_capacity_calibration.py` measures the capacity used by both paths, while
`workload_builder.py` contains its small set of shared helpers.

See [WORKLOADS.md](WORKLOADS.md) for the capacity-scaled workflow.

## Run F1

Run all registered F1 treatments on one trace:

```bash
.venv/bin/python benchmarks/lyraserve_tail/run_f1_baselines.py \
  --config benchmarks/lyraserve_tail/f1_config.yaml \
  --trace azure=benchmark_results/workloads/azure_conversation/azure_conversation_rho0p9.jsonl \
  --output-dir benchmark_results/admission_z/results/f1
```

Model, vLLM arguments, replay arguments, treatment order, method parameters,
and repetition count live in `f1_config.yaml`. If a parameter is not being
deliberately studied, leave it unchanged. Repeat `--trace` to run more than one
mixed dynamic trace.

Runs are always serial. A completed result is a valid result JSON containing
both `requests` and `summary`. Reusing the same `--output-dir` skips every such
result and continues at the first missing or incomplete job. Interrupted
`.partial` files are never treated as completed. The manifest is updated after
every successful run and contains `completed`, `remaining`, and `total` counts.

To inspect one job without running it:

```bash
.venv/bin/python benchmarks/lyraserve_tail/experiment_runner.py \
  --config benchmarks/lyraserve_tail/f1_config.yaml \
  --treatment full \
  --trace benchmark_results/workloads/azure_conversation/azure_conversation_rho0p9.jsonl \
  --output /tmp/full.json \
  --dry-run
```

F1 currently includes:

- `fcfs`
- `sjf`
- `instant_utilization`
- `instant_debt`
- `ema_utilization`
- `concur_aimd`
- `reactive_preemption`
- `full`

`replay_trace.py` realizes each request's token counts through the completions
endpoint. Prefix caching is disabled by default because repeated synthetic token
IDs would otherwise create artificial cross-request cache hits.

## Result utilities

- `aggregate_repeat_results.py`: aggregate repeated result JSON files.
- `compare_online_results.py`: compare two replay result files.
