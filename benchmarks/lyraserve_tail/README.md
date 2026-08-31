# LyraServe-Tail F1 experiment

This directory maintains F1 scheduler comparisons on identical timed Azure
Conversation request traces. `experiment_runner.py` performs one server/replay
run, while `run_f1_baselines.py` expands treatments and repetitions serially.

## Generate an Azure workload

Edit the three values in `azure_workload.yaml`:

```yaml
window_start: 5700
request_count: 1200
arrival_scale: 0.13
```

Then run:

```bash
.venv/bin/python benchmarks/lyraserve_tail/generate_azure_workload.py \
  --config benchmarks/lyraserve_tail/azure_workload.yaml \
  --output-dir benchmark_results/workloads/azure_conversation
```

The generator downloads and verifies the pinned official Azure source when it
is not already available. It preserves the selected requests exactly and only
scales their relative arrival timestamps. It writes JSONL directly and does not
create a capacity profile, suite manifest, or per-trace manifest.

See [WORKLOADS.md](WORKLOADS.md) for the parameter semantics.

## Run F1

```bash
.venv/bin/python benchmarks/lyraserve_tail/run_f1_baselines.py \
  --config benchmarks/lyraserve_tail/f1_config.yaml \
  --trace azure=benchmark_results/workloads/azure_conversation/azure_start5700_n1200_scale0p13.jsonl \
  --output-dir benchmark_results/f1
```

Model, vLLM arguments, replay warm-up, treatments, and repetition count live in
`f1_config.yaml`. Runs are serial and completed result files are resumable.

To inspect one job without running it:

```bash
.venv/bin/python benchmarks/lyraserve_tail/experiment_runner.py \
  --config benchmarks/lyraserve_tail/f1_config.yaml \
  --treatment full \
  --trace benchmark_results/workloads/azure_conversation/azure_start5700_n1200_scale0p13.jsonl \
  --output /tmp/full.json \
  --dry-run
```

`replay_trace.py` realizes each request's token counts through the completions
endpoint. Prefix caching is disabled by default because repeated synthetic token
IDs would otherwise create artificial cross-request cache hits.
