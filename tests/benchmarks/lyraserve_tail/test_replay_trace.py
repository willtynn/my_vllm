# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from benchmarks.lyraserve_tail.replay_trace import (
    load_trace,
    parse_prometheus_metrics,
    summarize,
    summarize_attribution,
    summarize_z_timeseries,
    z_timeseries_sample,
)


def test_summary_reports_all_requested_quantiles_and_slo() -> None:
    results = [
        {
            "status": 200,
            "latency_s": value,
            "ttft_s": value / 2,
            "started_offset_s": 0.0,
            "finished_offset_s": value,
            "output_tokens": 10,
            "_inter_token_latencies_s": [value / 10],
        }
        for value in (1.0, 2.0, 3.0, 4.0)
    ]

    summary = summarize(results, ttft_slo_s=1.0, ttlt_slo_s=3.0)

    assert summary["p50_ttft_s"] == 1.0
    assert summary["p95_ttlt_s"] == 4.0
    assert summary["p99_tbt_s"] == 0.4
    assert summary["ttft_slo_attainment"] == 0.5
    assert summary["ttlt_slo_attainment"] == 0.75


def test_summary_excludes_warmup_and_reports_long_request_slope() -> None:
    results = [
        {
            "status": 200,
            "latency_s": latency,
            "ttft_s": latency / 2,
            "started_offset_s": float(index),
            "finished_offset_s": float(index) + latency,
            "output_tokens": output_tokens,
            "sequence_index": index,
            "warmup": warmup,
            "_inter_token_latencies_s": [],
        }
        for index, (latency, output_tokens, warmup) in enumerate(
            (
                (100.0, 1000, True),
                (1.0, 10, False),
                (2.0, 20, False),
                (5.0, 100, False),
                (7.0, 100, False),
            )
        )
    ]

    summary = summarize(results)

    assert summary["measured_requests"] == 4
    assert summary["warmup_discarded"] == 1
    assert summary["p99_ttlt_s"] == 7.0
    assert summary["long_request_count"] == 2
    assert summary["long_request_latency_vs_sequence_slope"] == 2.0


def test_parse_prometheus_metrics_aggregates_engine_labels() -> None:
    payload = """
# HELP vllm:capacity_preemptions test
vllm:capacity_preemptions{engine="0"} 7
vllm:capacity_preemptions{engine="1"} 5
vllm:request_requeue_time_seconds_sum{engine="0"} 2.5
"""

    metrics = parse_prometheus_metrics(payload)

    assert metrics["vllm:capacity_preemptions"] == 12
    assert metrics["vllm:request_requeue_time_seconds_sum"] == 2.5


def test_load_trace_ignores_non_scheduler_metadata(tmp_path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text(
        '{"at_s": 0, "request_id": "r0", "prompt_tokens": 8, '
        '"output_tokens": 4, "legacy_metadata": "ignored"}\n'
    )

    requests = load_trace(trace_path)

    assert len(requests) == 1
    assert requests[0].request_id == "r0"


def test_summarize_attribution_uses_run_delta() -> None:
    before = {
        "vllm:num_preemptions_total": 10,
        "vllm:preemption_recompute_tokens": 100,
        "vllm:request_preemptions_count": 20,
        "vllm:request_queue_time_seconds_sum": 5.0,
        "vllm:request_requeue_time_seconds_sum": 1.0,
        "vllm:recompute_arrival_tokens": 50,
        "vllm:recomputed_tokens": 40,
        "vllm:useful_progress_tokens": 1000,
    }
    after = {
        "vllm:num_preemptions_total": 14,
        "vllm:preemption_recompute_tokens": 164,
        "vllm:request_preemptions_count": 24,
        "vllm:request_queue_time_seconds_sum": 9.0,
        "vllm:request_requeue_time_seconds_sum": 2.0,
        "vllm:recompute_arrival_tokens": 80,
        "vllm:recomputed_tokens": 70,
        "vllm:useful_progress_tokens": 1200,
    }

    attribution = summarize_attribution(before, after)

    assert attribution["preemptions"] == 4
    assert attribution["recompute_tokens"] == 64
    assert attribution["mean_initial_queue_time_s"] == 1.0
    assert attribution["mean_requeue_time_s"] == 0.25
    assert attribution["recompute_arrival_tokens"] == 30
    assert attribution["recomputed_tokens"] == 30
    assert attribution["invalidation_to_useful_ratio"] == 0.15
    assert attribution["recompute_amplification_ratio"] == 1.15


def test_z_timeseries_summary_captures_transient_peak() -> None:
    first = z_timeseries_sample(
        {
            "vllm:recompute_virtual_queue": 0,
            "vllm:admission_threshold": 0.8,
        },
        0.0,
    )
    peak = z_timeseries_sample(
        {
            "vllm:recompute_virtual_queue": 40,
            "vllm:admission_threshold": 0.6,
        },
        1.0,
    )
    final = z_timeseries_sample(
        {
            "vllm:recompute_virtual_queue": 10,
            "vllm:admission_threshold": 0.7,
        },
        2.0,
    )

    summary = summarize_z_timeseries([first, peak, final])

    assert summary["max_recompute_virtual_queue"] == 40
    assert summary["final_recompute_virtual_queue"] == 10
    assert summary["mean_admission_threshold"] == pytest.approx(0.7)
    assert summary["min_admission_threshold"] == 0.6
    assert summary["max_admission_threshold"] == 0.8
    assert summary["final_admission_threshold"] == 0.7
