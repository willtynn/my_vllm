# Motivation experiment

This directory contains only executable scripts and authoritative configs.
Generated traces, results, manifests, and server/replay logs are written under
`benchmark_results/motivation/`.

## Layout

```text
benchmarks/lyraserve_tail/motivation/
  configs/burstgpt_workload.yaml
  configs/experiment.yaml
  analyze_burstgpt_results.py
  generate_workload.sh
  run_experiment.sh

benchmark_results/motivation/
  workloads/
  results/
```

The main experiment serves
`deepseek-ai/DeepSeek-R1-Distill-Llama-8B` on GPU 6 with the default FCFS
scheduler. Prefix caching is explicitly disabled; memory, KV capacity,
batching, and chunked-prefill settings retain vLLM defaults. The model length
is explicitly capped at 8192 tokens.

## Generate the workload

The default source is
`benchmark_results/admission_z/source/BurstGPT_without_fails_2.csv`:

```bash
benchmarks/lyraserve_tail/motivation/generate_workload.sh
```

Set `BURSTGPT_SOURCE` to use another location. Pass a workload YAML as the
first argument to use another three-parameter configuration. A file supplied
this way is allowed to be a valid prefix/subset of the official CSV; only its
schema and the requested filtered window are validated.

## Run

```bash
benchmarks/lyraserve_tail/motivation/run_experiment.sh
```

By default, the script runs scales 32, 40, 48, 56, 64, and 72 serially. At each
scale it runs native FCFS and fixed 0.7, 0.8, and 0.9 committed-ratio admission
guards in separate resumable output directories. Pass scale values
to override that list, for example:

```bash
benchmarks/lyraserve_tail/motivation/run_experiment.sh 64 56 48 40
```

Each treatment uses a fresh server. Completed result files are resumable and
are skipped on rerun. Native results are stored in `results_scaleN`; fixed
admission results are stored in `results_fixed07_scaleN`,
`results_fixed08_scaleN`, and `results_fixed09_scaleN`.

`arrival_scale: 64.0` is an initial calibration point, not a claimed capacity
threshold. After the first run, create additional three-parameter workload
configs and vary only `arrival_scale` around the observed preemption knee.

## Analyze the mechanism chain

The motivation analysis uses the BurstGPT runs only. It defines raw compute as
useful progress plus recomputed tokens and goodput as useful progress per wall
time. This directly exposes the capacity consumed by lock-in recomputation.

```bash
.venv/bin/python \
  benchmarks/lyraserve_tail/motivation/analyze_burstgpt_results.py
```

The CSV, JSON, Markdown report, and figure are written to
`benchmark_results/motivation/analysis/`.

For a load-scaling motivation figure, use a common post-warmup observation
window. This prevents the fixed request count and compressed trace horizon from
making goodput grow mechanically with `arrival_scale`:

```bash
.venv/bin/python \
  benchmarks/lyraserve_tail/motivation/analyze_burstgpt_results.py \
  --scales 32 40 48 56 64 \
  --repetition 1 \
  --measurement-window-s 1200 \
  --output-dir benchmark_results/motivation/analysis_scale32_64_repeat01_window1200
```
