#!/usr/bin/env python3
"""Summarize controlled length sweeps and select the best static threshold."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import yaml

OBJECTIVES = {
    "output_throughput": (
        "summary",
        "output_throughput_tokens_per_s",
        True,
    ),
    "makespan": ("summary", "makespan_s", False),
    "mean_latency": ("summary", "mean_latency_s", False),
    "p95_latency": ("summary", "p95_latency_s", False),
}

REPORTED_METRICS = {
    "output_throughput_tokens_per_s": (
        "summary",
        "output_throughput_tokens_per_s",
    ),
    "makespan_s": ("summary", "makespan_s"),
    "mean_latency_s": ("summary", "mean_latency_s"),
    "p95_latency_s": ("summary", "p95_latency_s"),
    "p95_itl_s": ("summary", "p95_itl_s"),
    "preemptions": ("attribution", "preemptions"),
    "invalidation_to_useful_ratio": (
        "attribution",
        "invalidation_to_useful_ratio",
    ),
}


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return payload


def static_thresholds(config: dict[str, Any]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for name, treatment in config.get("treatments", {}).items():
        if not isinstance(treatment, dict):
            continue
        if treatment.get("scheduling_policy") != "static_threshold":
            continue
        args = treatment.get("args", {})
        threshold = args.get("lyraserve_tail_admission_upper_ratio")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError(f"static treatment {name!r} has no numeric threshold")
        thresholds[name] = float(threshold)
    if not thresholds:
        raise ValueError("runner config contains no static_threshold treatments")
    return thresholds


def _stat(
    aggregate: dict[str, Any],
    trace_label: str,
    treatment: str,
    section: str,
    metric: str,
) -> tuple[float | None, float | None, int]:
    raw = (
        aggregate.get(trace_label, {})
        .get(treatment, {})
        .get(section, {})
        .get(metric, {})
    )
    if not isinstance(raw, dict):
        return None, None, 0
    mean = raw.get("mean")
    ci = raw.get("ci95_half_width")
    n = raw.get("n", 0)
    if not isinstance(mean, (int, float)) or not math.isfinite(float(mean)):
        return None, None, 0
    ci_value = (
        float(ci)
        if isinstance(ci, (int, float)) and math.isfinite(float(ci))
        else None
    )
    return float(mean), ci_value, int(n)


def build_summary_rows(
    result_manifest: dict[str, Any],
    workload_manifest: dict[str, Any],
    runner_config: dict[str, Any],
    objective: str,
) -> list[dict[str, Any]]:
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective: {objective}")
    thresholds = static_thresholds(runner_config)
    aggregate = result_manifest.get("aggregate", {})
    if not isinstance(aggregate, dict):
        raise ValueError("result manifest has no aggregate mapping")

    rows: list[dict[str, Any]] = []
    for trace in workload_manifest.get("traces", []):
        if not isinstance(trace, dict):
            continue
        trace_label = str(trace["label"])
        source_sweep = str(trace["sweep"])
        sweeps = ("input", "output") if source_sweep == "baseline" else (source_sweep,)
        for sweep in sweeps:
            sweep_value = (
                int(trace["prompt_tokens"])
                if sweep == "input"
                else int(trace["output_tokens"])
            )
            for treatment, threshold in sorted(
                thresholds.items(), key=lambda item: item[1]
            ):
                objective_section, objective_metric, _ = OBJECTIVES[objective]
                objective_mean, objective_ci, objective_n = _stat(
                    aggregate,
                    trace_label,
                    treatment,
                    objective_section,
                    objective_metric,
                )
                if objective_mean is None:
                    continue
                row: dict[str, Any] = {
                    "sweep": sweep,
                    "sweep_value_tokens": sweep_value,
                    "trace_label": trace_label,
                    "source_sweep": source_sweep,
                    "prompt_tokens": int(trace["prompt_tokens"]),
                    "output_tokens": int(trace["output_tokens"]),
                    "treatment": treatment,
                    "threshold": threshold,
                    "objective": objective,
                    "objective_mean": objective_mean,
                    "objective_ci95_half_width": objective_ci,
                    "objective_n": objective_n,
                    "is_best": False,
                }
                for output_name, (section, metric) in REPORTED_METRICS.items():
                    mean, ci, n = _stat(
                        aggregate, trace_label, treatment, section, metric
                    )
                    row[f"{output_name}_mean"] = mean
                    row[f"{output_name}_ci95_half_width"] = ci
                    row[f"{output_name}_n"] = n
                rows.append(row)

    maximize = OBJECTIVES[objective][2]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["sweep"], row["trace_label"]), []).append(row)
    for group in groups.values():
        best = (max if maximize else min)(
            group,
            key=lambda row: float(row["objective_mean"]),
        )
        best["is_best"] = True
    return rows


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("no completed static-threshold results were found")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_best_thresholds(rows: list[dict[str, Any]]) -> None:
    best_rows = sorted(
        (row for row in rows if row["is_best"]),
        key=lambda row: (row["sweep"], row["sweep_value_tokens"]),
    )
    print(
        f"{'sweep':8} {'prompt':>8} {'output':>8} {'best':>7} "
        f"{'objective mean':>16} {'95% CI':>12} {'n':>4}"
    )
    for row in best_rows:
        ci = row["objective_ci95_half_width"]
        ci_text = "n/a" if ci is None else f"±{ci:.4f}"
        print(
            f"{row['sweep']:8} {row['prompt_tokens']:8d} "
            f"{row['output_tokens']:8d} {row['threshold']:7.3f} "
            f"{row['objective_mean']:16.4f} {ci_text:>12} "
            f"{row['objective_n']:4d}"
        )


def analyze(
    result_manifest_path: Path,
    workload_manifest_path: Path,
    runner_config_path: Path | None,
    output_path: Path,
    objective: str,
) -> list[dict[str, Any]]:
    result_manifest = _load_json(result_manifest_path)
    workload_manifest = _load_json(workload_manifest_path)
    if runner_config_path is None:
        configured_path = result_manifest.get("config")
        if not configured_path:
            raise ValueError("result manifest does not identify its runner config")
        runner_config_path = Path(str(configured_path))
    runner_config = _load_yaml(runner_config_path)
    rows = build_summary_rows(
        result_manifest,
        workload_manifest,
        runner_config,
        objective,
    )
    write_summary_csv(output_path, rows)
    print_best_thresholds(rows)
    print(f"Wrote {output_path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-manifest", type=Path, required=True)
    parser.add_argument("--workload-manifest", type=Path, required=True)
    parser.add_argument(
        "--runner-config",
        type=Path,
        help="Defaults to the config recorded in the result manifest.",
    )
    parser.add_argument(
        "--objective",
        choices=sorted(OBJECTIVES),
        default="output_throughput",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Defaults to length_sweep_summary.csv beside the result manifest.",
    )
    args = parser.parse_args()
    output = args.output or args.result_manifest.parent / "length_sweep_summary.csv"
    analyze(
        args.result_manifest,
        args.workload_manifest,
        args.runner_config,
        output,
        args.objective,
    )


if __name__ == "__main__":
    main()
