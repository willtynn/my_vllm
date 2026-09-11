#!/usr/bin/env python3
"""Replay a timed JSONL trace against the OpenAI completions endpoint."""

import argparse
import asyncio
import json
import math
import re
import statistics
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import aiohttp


@dataclass(frozen=True)
class TraceRequest:
    at_s: float
    request_id: str
    prompt_tokens: int
    output_tokens: int
    sequence_index: int = 0
    warmup: bool = False


def load_trace(path: Path) -> list[TraceRequest]:
    requests: list[TraceRequest] = []
    with path.open(encoding="utf-8") as trace_file:
        for line_number, line in enumerate(trace_file, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                request = TraceRequest(
                    at_s=float(item["at_s"]),
                    request_id=str(item["request_id"]),
                    prompt_tokens=int(item["prompt_tokens"]),
                    output_tokens=int(item["output_tokens"]),
                    warmup=bool(item.get("warmup", False)),
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid trace line {line_number}: {error}"
                ) from error
            if request.at_s < 0:
                raise ValueError(f"at_s must be non-negative on line {line_number}")
            if request.prompt_tokens <= 0 or request.output_tokens <= 0:
                raise ValueError(
                    f"Token lengths must be positive on line {line_number}"
                )
            requests.append(request)
    ordered = sorted(requests, key=lambda request: request.at_s)
    return [
        replace(request, sequence_index=index) for index, request in enumerate(ordered)
    ]


async def send_request(
    session: aiohttp.ClientSession,
    endpoint: str,
    model: str,
    token_id: int,
    prompt_token_mode: str,
    prompt_token_span: int,
    request: TraceRequest,
    trace_start: float,
) -> dict[str, Any]:
    delay_s = trace_start + request.at_s - time.monotonic()
    if delay_s > 0:
        await asyncio.sleep(delay_s)

    request_token_id = token_id
    if prompt_token_mode == "request_unique":
        request_token_id += request.sequence_index % prompt_token_span
    payload = {
        "model": model,
        "prompt": [request_token_id] * request.prompt_tokens,
        "max_tokens": request.output_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"x-request-id": request.request_id}
    started_at = time.monotonic()
    async with session.post(endpoint, json=payload, headers=headers) as response:
        result = {
            "request_id": request.request_id,
            "at_s": request.at_s,
            "prompt_tokens": request.prompt_tokens,
            "output_tokens": request.output_tokens,
            "sequence_index": request.sequence_index,
            "warmup": request.warmup,
            "started_offset_s": started_at - trace_start,
            "status": response.status,
        }
        if response.status >= 400:
            result["latency_s"] = time.monotonic() - started_at
            result["ttft_s"] = None
            result["error"] = (await response.text())[:500]
            return result

        first_token_at: float | None = None
        previous_token_at: float | None = None
        inter_token_latencies: list[float] = []
        line_buffer = ""
        async for chunk in response.content.iter_any():
            line_buffer += chunk.decode("utf-8")
            while "\n" in line_buffer:
                line, line_buffer = line_buffer.split("\n", 1)
                line = line.strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    continue
                try:
                    message = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = message.get("choices") or []
                if choices and choices[0].get("text"):
                    token_at = time.monotonic()
                    if first_token_at is None:
                        first_token_at = token_at
                    elif previous_token_at is not None:
                        inter_token_latencies.append(token_at - previous_token_at)
                    previous_token_at = token_at

        finished_at = time.monotonic()
        result["latency_s"] = finished_at - started_at
        result["finished_offset_s"] = finished_at - trace_start
        result["ttft_s"] = (
            first_token_at - started_at if first_token_at is not None else None
        )
        result["_inter_token_latencies_s"] = inter_token_latencies
        return result


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return math.nan
    values = sorted(values)
    return values[max(math.ceil(quantile * len(values)) - 1, 0)]


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def linear_regression_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return math.nan
    x_mean = statistics.fmean(xs)
    y_mean = statistics.fmean(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    if denominator == 0.0:
        return math.nan
    return (
        sum((x_value - x_mean) * (y_value - y_mean) for x_value, y_value in zip(xs, ys))
        / denominator
    )


def summarize(
    results: list[dict[str, Any]],
    ttft_slo_s: float | None = None,
    ttlt_slo_s: float | None = None,
) -> dict[str, Any]:
    measured = [result for result in results if not result.get("warmup", False)]
    successful = [result for result in measured if result["status"] < 400]
    latencies = [result["latency_s"] for result in successful]
    ttfts = [result["ttft_s"] for result in successful if result["ttft_s"] is not None]
    inter_token_latencies = [
        latency
        for result in successful
        for latency in result.get("_inter_token_latencies_s", [])
    ]
    run_start = min((result["started_offset_s"] for result in successful), default=0.0)
    run_finish = max(
        (result["finished_offset_s"] for result in successful), default=run_start
    )
    makespan_s = max(run_finish - run_start, 0.0)
    long_output_cutoff = percentile(
        [float(result["output_tokens"]) for result in successful], 0.75
    )
    long_requests = [
        result for result in successful if result["output_tokens"] >= long_output_cutoff
    ]
    starvation_slope = linear_regression_slope(
        [
            float(result.get("sequence_index", index))
            for index, result in enumerate(long_requests)
        ],
        [float(result["latency_s"]) for result in long_requests],
    )
    return {
        "requests": len(results),
        "measured_requests": len(measured),
        "warmup_discarded": len(results) - len(measured),
        "successful": len(successful),
        "mean_ttft_s": mean(ttfts),
        "p50_ttft_s": percentile(ttfts, 0.50),
        "p95_ttft_s": percentile(ttfts, 0.95),
        "p99_ttft_s": percentile(ttfts, 0.99),
        "max_ttft_s": max(ttfts, default=math.nan),
        "mean_latency_s": mean(latencies),
        "p50_latency_s": percentile(latencies, 0.50),
        "p95_latency_s": percentile(latencies, 0.95),
        "p99_latency_s": percentile(latencies, 0.99),
        "max_latency_s": max(latencies, default=math.nan),
        "p50_ttlt_s": percentile(latencies, 0.50),
        "p95_ttlt_s": percentile(latencies, 0.95),
        "p99_ttlt_s": percentile(latencies, 0.99),
        "mean_itl_s": mean(inter_token_latencies),
        "p50_itl_s": percentile(inter_token_latencies, 0.50),
        "p95_itl_s": percentile(inter_token_latencies, 0.95),
        "p99_itl_s": percentile(inter_token_latencies, 0.99),
        "max_itl_s": max(inter_token_latencies, default=math.nan),
        "p50_tbt_s": percentile(inter_token_latencies, 0.50),
        "p95_tbt_s": percentile(inter_token_latencies, 0.95),
        "p99_tbt_s": percentile(inter_token_latencies, 0.99),
        "ttft_slo_attainment": (
            sum(value <= ttft_slo_s for value in ttfts) / len(measured)
            if ttft_slo_s is not None and measured
            else None
        ),
        "ttlt_slo_attainment": (
            sum(value <= ttlt_slo_s for value in latencies) / len(measured)
            if ttlt_slo_s is not None and measured
            else None
        ),
        "long_request_output_token_cutoff": long_output_cutoff,
        "long_request_count": len(long_requests),
        "long_request_latency_vs_sequence_slope": starvation_slope,
        "makespan_s": makespan_s,
        "request_throughput_rps": (
            len(successful) / makespan_s if makespan_s > 0.0 else math.nan
        ),
        "output_throughput_tokens_per_s": (
            sum(result["output_tokens"] for result in successful) / makespan_s
            if makespan_s > 0.0
            else math.nan
        ),
    }


PROMETHEUS_SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+"
    r"(?P<value>[-+a-zA-Z0-9.eE]+)(?:\s+\d+)?$"
)


def parse_prometheus_metrics(payload: str) -> dict[str, float]:
    """Aggregate Prometheus samples by metric name for a single-engine run."""
    metrics: dict[str, float] = {}
    for line in payload.splitlines():
        match = PROMETHEUS_SAMPLE_RE.match(line)
        if match is None:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        name = match.group("name")
        metrics[name] = metrics.get(name, 0.0) + value
    return metrics


async def fetch_metrics(
    session: aiohttp.ClientSession, metrics_url: str | None
) -> dict[str, float]:
    if metrics_url is None:
        return {}
    async with session.get(metrics_url) as response:
        response.raise_for_status()
        return parse_prometheus_metrics(await response.text())


Z_TIMESERIES_METRICS = {
    "kv_cache_usage": "vllm:kv_cache_usage_perc",
    "running_requests": "vllm:num_requests_running",
    "waiting_requests": "vllm:num_requests_waiting",
    "recompute_virtual_queue": "vllm:recompute_virtual_queue",
    "reported_max_recompute_virtual_queue": "vllm:max_recompute_virtual_queue",
    "admission_threshold": "vllm:admission_threshold",
    "recompute_arrival_tokens": "vllm:recompute_arrival_tokens",
    "recomputed_tokens": "vllm:recomputed_tokens",
    "useful_progress_tokens": "vllm:useful_progress_tokens",
    "invalidation_to_useful_ratio": "vllm:invalidation_to_useful_ratio",
    "recompute_amplification_ratio": "vllm:recompute_amplification_ratio",
    "preemptions": "vllm:num_preemptions_total",
    "capacity_preemptions": "vllm:capacity_preemptions",
    "pressure_admission_deferrals": "vllm:pressure_admission_deferrals",
}


def z_timeseries_sample(
    metrics: dict[str, float], elapsed_s: float
) -> dict[str, float | None]:
    return {
        "elapsed_s": elapsed_s,
        **{
            output_name: metrics.get(metric_name)
            for output_name, metric_name in Z_TIMESERIES_METRICS.items()
        },
    }


async def sample_metrics_until_stopped(
    session: aiohttp.ClientSession,
    metrics_url: str,
    trace_start: float,
    interval_s: float,
    stop_event: asyncio.Event,
    samples: list[dict[str, float | None]],
) -> None:
    while True:
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
            return
        except TimeoutError:
            pass
        try:
            metrics = await fetch_metrics(session, metrics_url)
        except (aiohttp.ClientError, TimeoutError):
            continue
        samples.append(z_timeseries_sample(metrics, time.monotonic() - trace_start))


async def fetch_metrics_at_offset(
    session: aiohttp.ClientSession,
    metrics_url: str,
    trace_start: float,
    offset_s: float,
) -> dict[str, float]:
    delay_s = trace_start + offset_s - time.monotonic()
    if delay_s > 0.0:
        await asyncio.sleep(delay_s)
    return await fetch_metrics(session, metrics_url)


def summarize_z_timeseries(
    samples: list[dict[str, float | None]],
) -> dict[str, float | None]:
    summary: dict[str, float | None] = {"samples": float(len(samples))}
    for name in ("recompute_virtual_queue",):
        values = [
            float(sample[name]) for sample in samples if sample.get(name) is not None
        ]
        summary[f"mean_{name}"] = mean(values) if values else None
        summary[f"max_{name}"] = max(values) if values else None
        summary[f"final_{name}"] = values[-1] if values else None
    for name in ("reported_max_recompute_virtual_queue",):
        values = [
            float(sample[name]) for sample in samples if sample.get(name) is not None
        ]
        summary[name] = values[-1] if values else None
    values = [
        float(sample["admission_threshold"])
        for sample in samples
        if sample.get("admission_threshold") is not None
    ]
    summary["mean_admission_threshold"] = mean(values) if values else None
    summary["min_admission_threshold"] = min(values) if values else None
    summary["max_admission_threshold"] = max(values) if values else None
    summary["final_admission_threshold"] = values[-1] if values else None
    return summary


def metric_delta(
    before: dict[str, float],
    after: dict[str, float],
    *names: str,
) -> float | None:
    for name in names:
        if name in after:
            return after[name] - before.get(name, 0.0)
    return None


def summarize_attribution(
    before: dict[str, float], after: dict[str, float]
) -> dict[str, float | None]:
    completed = metric_delta(before, after, "vllm:request_preemptions_count")
    requeue_sum = metric_delta(before, after, "vllm:request_requeue_time_seconds_sum")
    queue_sum = metric_delta(before, after, "vllm:request_queue_time_seconds_sum")
    recompute_arrivals = metric_delta(before, after, "vllm:recompute_arrival_tokens")
    recomputed_tokens = metric_delta(before, after, "vllm:recomputed_tokens")
    useful_progress = metric_delta(before, after, "vllm:useful_progress_tokens")
    return {
        "preemptions": metric_delta(
            before, after, "vllm:num_preemptions_total", "vllm:num_preemptions"
        ),
        "capacity_preemptions": metric_delta(
            before, after, "vllm:capacity_preemptions"
        ),
        "recompute_tokens": metric_delta(
            before,
            after,
            "vllm:preemption_recompute_tokens",
            "vllm:request_recompute_tokens_sum",
        ),
        "capacity_recompute_tokens": metric_delta(
            before, after, "vllm:capacity_recompute_tokens"
        ),
        "initial_queue_time_total_s": queue_sum,
        "requeue_time_total_s": requeue_sum,
        "mean_initial_queue_time_s": (
            queue_sum / completed
            if queue_sum is not None and completed is not None and completed > 0
            else None
        ),
        "mean_requeue_time_s": (
            requeue_sum / completed
            if requeue_sum is not None and completed is not None and completed > 0
            else None
        ),
        "pressure_admission_deferrals": metric_delta(
            before, after, "vllm:pressure_admission_deferrals"
        ),
        "recompute_arrival_tokens": recompute_arrivals,
        "recomputed_tokens": recomputed_tokens,
        "useful_progress_tokens": useful_progress,
        "invalidation_to_useful_ratio": (
            recompute_arrivals / useful_progress
            if recompute_arrivals is not None
            and useful_progress is not None
            and useful_progress > 0
            else None
        ),
        "recompute_amplification_ratio": (
            1.0 + recomputed_tokens / useful_progress
            if recomputed_tokens is not None
            and useful_progress is not None
            and useful_progress > 0
            else None
        ),
        "max_recompute_virtual_queue": after.get("vllm:max_recompute_virtual_queue"),
    }


async def replay(args: argparse.Namespace) -> None:
    if args.metrics_sample_interval_s <= 0.0:
        raise ValueError("metrics_sample_interval_s must be positive")
    if args.prompt_token_span <= 0:
        raise ValueError("prompt_token_span must be positive")
    if args.warmup_requests < 0:
        raise ValueError("warmup_requests cannot be negative")
    trace = [
        replace(
            request,
            warmup=request.warmup or request.sequence_index < args.warmup_requests,
        )
        for request in load_trace(args.trace)
    ]
    metrics_url = args.metrics_url or None
    timeout = aiohttp.ClientTimeout(total=args.timeout_s)
    connector = aiohttp.TCPConnector(limit=0)
    trace_start = time.monotonic()
    measurement_start_s = min(
        (request.at_s for request in trace if not request.warmup),
        default=0.0,
    )
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        metrics_before = await fetch_metrics(session, metrics_url)
        measurement_metrics_task = (
            asyncio.create_task(
                fetch_metrics_at_offset(
                    session,
                    metrics_url,
                    trace_start,
                    measurement_start_s,
                )
            )
            if metrics_url and measurement_start_s > 0.0
            else None
        )
        z_timeseries = [z_timeseries_sample(metrics_before, 0.0)]
        metrics_stop_event = asyncio.Event()
        metrics_sampler = (
            asyncio.create_task(
                sample_metrics_until_stopped(
                    session,
                    metrics_url,
                    trace_start,
                    args.metrics_sample_interval_s,
                    metrics_stop_event,
                    z_timeseries,
                )
            )
            if metrics_url
            else None
        )
        tasks = [
            asyncio.create_task(
                send_request(
                    session,
                    args.endpoint,
                    args.model,
                    args.token_id,
                    args.prompt_token_mode,
                    args.prompt_token_span,
                    request,
                    trace_start,
                )
            )
            for request in trace
        ]
        results = []
        for completed in asyncio.as_completed(tasks):
            result = await completed
            results.append(result)
            printable_result = {
                key: value for key, value in result.items() if not key.startswith("_")
            }
            print(json.dumps(printable_result, sort_keys=True), flush=True)
        metrics_stop_event.set()
        if metrics_sampler is not None:
            await metrics_sampler
        metrics_after = await fetch_metrics(session, metrics_url)
        z_timeseries.append(
            z_timeseries_sample(metrics_after, time.monotonic() - trace_start)
        )
        measurement_metrics = (
            await measurement_metrics_task
            if measurement_metrics_task is not None
            else metrics_before
        )
    measured_z_timeseries = [
        {
            **sample,
            "elapsed_s": float(sample["elapsed_s"] or 0.0) - measurement_start_s,
        }
        for sample in z_timeseries
        if float(sample["elapsed_s"] or 0.0) >= measurement_start_s
    ]
    attribution = summarize_attribution(measurement_metrics, metrics_after)
    z_stability = summarize_z_timeseries(measured_z_timeseries)
    summary = summarize(results, args.ttft_slo_s, args.ttlt_slo_s)
    for result in results:
        result.pop("_inter_token_latencies_s", None)
    payload = {
        "model": args.model,
        "endpoint": args.endpoint,
        "trace": str(args.trace),
        "summary": summary,
        "attribution": attribution,
        "z_stability": z_stability,
        "measurement_start_s": measurement_start_s,
        "z_timeseries": measured_z_timeseries,
        "requests": sorted(results, key=lambda result: result["at_s"]),
    }
    print("\nSummary")
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    if metrics_url:
        print("\nAttribution")
        print(json.dumps(attribution, indent=2, sort_keys=True))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"Wrote result to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8000/v1/completions",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--token-id",
        type=int,
        default=42,
        help="A valid non-special token ID for the served model.",
    )
    parser.add_argument(
        "--prompt-token-mode",
        choices=("fixed", "request_unique"),
        default="fixed",
        help=(
            "Use one token ID for every request, or a deterministic distinct "
            "token ID per request to avoid artificial cross-request prefix hits."
        ),
    )
    parser.add_argument(
        "--prompt-token-span",
        type=int,
        default=30000,
        help="Number of IDs available to request_unique mode.",
    )
    parser.add_argument("--timeout-s", type=float, default=3600.0)
    parser.add_argument("--metrics-sample-interval-s", type=float, default=0.5)
    parser.add_argument("--warmup-requests", type=int, default=0)
    parser.add_argument("--ttft-slo-s", type=float)
    parser.add_argument("--ttlt-slo-s", type=float)
    parser.add_argument(
        "--metrics-url",
        default="http://127.0.0.1:8000/metrics",
        help=(
            "Prometheus endpoint used for preemption/wait attribution; empty disables."
        ),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(replay(parse_args()))
