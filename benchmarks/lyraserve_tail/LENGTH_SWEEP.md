# Controlled input/output length threshold experiment

This experiment changes one request-length dimension at a time while preserving
all 1,200 request IDs and arrival timestamps from the Azure window beginning at
8213. It is intended to identify whether the best static KV-admission threshold
moves with prompt length or generation length.

## Design

- Baseline: 1,440 prompt tokens and 150 output tokens.
- Input sweep: 512, 1,024, 2,048, and 4,096 prompt tokens; output fixed at 150.
- Output sweep: 32, 64, 256, and 512 output tokens; prompt fixed at 1,440.
- Admission thresholds: 0.75 through 0.95, with 0.025 resolution around 0.85.
- Repetitions: three; the first 60 of 1,200 requests are excluded as warm-up.
- Offered rate: about 6.23 requests/s for every variant, high enough to keep the
  4090 saturated while preserving the Azure burst shape.
- Primary objective: maximum output-token throughput. Since every threshold sees
  the same work within one trace, this is equivalent to minimum makespan.

The workload configuration is `length_sweep_workload_4090.yaml`; GPU, model,
replay, and threshold settings are in `f1_length_sweep_4090.yaml`.

## Run

Generate the traces without starting a server:

```bash
.venv/bin/python benchmarks/lyraserve_tail/run_length_sweep_experiment.py \
  --generate-only
```

Inspect all server and replay commands:

```bash
.venv/bin/python benchmarks/lyraserve_tail/run_length_sweep_experiment.py \
  --dry-run --repetitions 1
```

Run one screening repetition:

```bash
.venv/bin/python benchmarks/lyraserve_tail/run_length_sweep_experiment.py \
  --repetitions 1
```

This screening pass is 9 traces x 8 thresholds = 72 fresh-server jobs. The full
three-repeat experiment is 216 jobs, so run it in a persistent terminal.

Then resume the same output directory and expand to three repetitions:

```bash
.venv/bin/python benchmarks/lyraserve_tail/run_length_sweep_experiment.py \
  --repetitions 3
```

Completed JSON results are skipped, so the second command retains repeat 001.
The default result directory is
`benchmark_results/4090/f1_length_sweep_075g`.

To regenerate only the report from existing results:

```bash
.venv/bin/python benchmarks/lyraserve_tail/run_length_sweep_experiment.py \
  --analyze-only
```

The report prints the best threshold at each input/output length and writes
`length_sweep_summary.csv`. Other supported objectives are `makespan`,
`mean_latency`, and `p95_latency` via `--objective`.

## Interpretation

Compare thresholds only within a generated trace. Across traces, output-token
throughput is not directly comparable because the amount of output work changes.
A monotonic reduction in the selected threshold as output length grows supports
the future-KV-growth hypothesis. Input lengths above the 2,048-token scheduler
batch size are especially important: later chunked-prefill growth is not fully
reserved at initial admission and may therefore require more headroom.

Do not claim a threshold shift when adjacent candidates have overlapping 95%
confidence intervals. Add thresholds around the apparent winner if it lands at
the edge of the configured grid.
