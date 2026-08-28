#!/usr/bin/env python3
"""Compare two JSON result files emitted by replay_trace.py."""

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load_result(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as result_file:
        payload = json.load(result_file)
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        raise ValueError(f"{path} does not contain a summary object")
    return payload


def improvement(native: float, candidate: float, lower_is_better: bool) -> float:
    if native == 0.0 or not math.isfinite(native) or not math.isfinite(candidate):
        return math.nan
    change = (candidate - native) / native
    return -change if lower_is_better else change


def format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def print_row(
    metric: str,
    native: Any,
    candidate: Any,
    lower_is_better: bool,
) -> None:
    if native is None or candidate is None:
        delta = math.nan
    else:
        delta = improvement(float(native), float(candidate), lower_is_better)
    delta_text = "n/a" if math.isnan(delta) else f"{delta:.2%}"
    print(
        f"{metric:34} {format_value(native):>12} "
        f"{format_value(candidate):>12} {delta_text:>13}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--candidate-name", default="candidate")
    args = parser.parse_args()

    native_result = load_result(args.native)
    candidate_result = load_result(args.candidate)
    native = native_result["summary"]
    candidate = candidate_result["summary"]
    metrics = (
        ("mean_ttft_s", True),
        ("p95_ttft_s", True),
        ("p99_ttft_s", True),
        ("max_ttft_s", True),
        ("mean_latency_s", True),
        ("p95_latency_s", True),
        ("p99_latency_s", True),
        ("max_latency_s", True),
        ("p95_itl_s", True),
        ("p99_itl_s", True),
        ("max_itl_s", True),
        ("request_throughput_rps", False),
        ("output_throughput_tokens_per_s", False),
    )
    print(f"Positive improvement means {args.candidate_name} is better")
    print(f"{'metric':34} {'native':>12} {args.candidate_name:>12} {'improvement':>13}")
    for metric, lower_is_better in metrics:
        print_row(
            metric,
            native.get(metric),
            candidate.get(metric),
            lower_is_better,
        )

    native_attribution = native_result.get("attribution", {})
    candidate_attribution = candidate_result.get("attribution", {})
    attribution_metrics = (
        "preemptions",
        "capacity_preemptions",
        "recompute_tokens",
        "capacity_recompute_tokens",
        "recompute_arrival_tokens",
        "recomputed_tokens",
        "invalidation_to_useful_ratio",
        "recompute_amplification_ratio",
        "max_recompute_virtual_queue",
        "initial_queue_time_total_s",
        "requeue_time_total_s",
        "mean_initial_queue_time_s",
        "mean_requeue_time_s",
        "pressure_admission_deferrals",
    )
    if native_attribution or candidate_attribution:
        print("\nAttribution (lower is better)")
        print(
            f"{'metric':34} {'native':>12} "
            f"{args.candidate_name:>12} {'improvement':>13}"
        )
        for metric in attribution_metrics:
            print_row(
                metric,
                native_attribution.get(metric),
                candidate_attribution.get(metric),
                True,
            )

    native_stability = native_result.get("z_stability", {})
    candidate_stability = candidate_result.get("z_stability", {})
    if native_stability or candidate_stability:
        print("\nZ stability (lower is better)")
        print(
            f"{'metric':34} {'native':>12} "
            f"{args.candidate_name:>12} {'improvement':>13}"
        )
        for metric in (
            "mean_recompute_virtual_queue",
            "max_recompute_virtual_queue",
            "reported_max_recompute_virtual_queue",
        ):
            print_row(
                metric,
                native_stability.get(metric),
                candidate_stability.get(metric),
                True,
            )


if __name__ == "__main__":
    main()
