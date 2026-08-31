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

No capacity calibration is performed. The generator produces no manifest; the
three input parameters and the pinned source fully define the resulting trace.
