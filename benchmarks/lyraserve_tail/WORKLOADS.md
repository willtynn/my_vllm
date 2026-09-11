# Azure Conversation workloads

All evaluated workloads are derived from one contiguous window of the pinned
Azure LLM Inference Trace 2023 Conversation dataset. Request order, prompt
tokens, output tokens, and relative burst shape are preserved.

## Configuration

`azure_workload.yaml` has exactly three parameters:

```yaml
window_start: 5700
request_count: 1200
arrival_scale: 0.13
```

- `window_start`: zero-based index of the first source request.
- `request_count`: number of consecutive source requests.
- `arrival_scale`: global arrival-rate multiplier. `2.0` halves all relative
  timestamps and doubles the arrival rate; `0.5` doubles the timestamps and
  halves the arrival rate.

The transformation is:

```text
replay_at_s = (source_timestamp - window_start_timestamp) / arrival_scale
```

To compare load points fairly, keep `window_start` and `request_count` fixed and
change only `arrival_scale`. Each run writes one self-describing filename such
as `azure_start5700_n1200_scale0p13.jsonl`.

Warm-up is an experiment concern and is configured under `replay` in the F1
configuration. Model, GPU, KV-cache, and scheduler parameters likewise do not
participate in workload generation.

## Piecewise-rate Azure workload

`azure_phased_workload.yaml` selects one contiguous Azure window but assigns a
different arrival-rate multiplier to each consecutive phase. It preserves
request order and every prompt/output length. The optional warmup segment is
marked in JSONL and followed by a settle gap so its scheduler state can drain
before measurement.

```bash
.venv/bin/python benchmarks/lyraserve_tail/generate_phased_azure_workload.py \
  --config benchmarks/lyraserve_tail/azure_phased_workload.yaml \
  --output benchmark_results/4090/workload/azure_phased_start840_n860.jsonl
```

The adjacent `.manifest.json` records exact phase boundaries and token-length
statistics. Use `analyze_phased_result.py RESULT MANIFEST` to report latency,
admission threshold, virtual queue, and counter deltas per phase.
Place those reports under `repeat_N` directories and use
`aggregate_phased_results.py` to compute means and 95% confidence intervals.

No capacity calibration is performed. The generator produces no manifest; the
three input parameters and the pinned source fully define the resulting trace.

## BurstGPT GPT-4 workloads

`burstgpt_workload.yaml` uses the same three parameters and time transform as
the Azure generator. The source is the pinned official v1.1
`BurstGPT_without_fails_2.csv` release. Before indexing, the converter retains
only GPT-4 rows with positive request and response token lengths.

The automatic-download path verifies the pinned source digest. `--source-csv`
also accepts a valid prefix or subset without a digest check; schema and window
bounds are still validated.

Consequently, `window_start` is a zero-based index into the filtered GPT-4
sequence, not a physical CSV row number. `request_count` selects consecutive
requests from that sequence, preserving their source order, token lengths, and
relative burst shape. Output request IDs contain the original physical CSV row
index so every generated request remains traceable to its source.
