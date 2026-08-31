#!/usr/bin/env python3
"""Generate one Azure Conversation workload from a three-parameter config."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

try:
    from .convert_azure_llm_trace import (
        AZURE_LLM_SOURCES,
        convert_window,
        ensure_source,
        file_sha256,
        load_azure_csv,
    )
except ImportError:
    from convert_azure_llm_trace import (
        AZURE_LLM_SOURCES,
        convert_window,
        ensure_source,
        file_sha256,
        load_azure_csv,
    )

DATASET = "conversation"
SOURCE_FILENAME = "AzureLLMInferenceTrace_conv.csv"
CONFIG_KEYS = {"window_start", "request_count", "arrival_scale"}


@dataclass(frozen=True)
class WorkloadConfig:
    window_start: int
    request_count: int
    arrival_scale: float


def load_workload_config(path: Path) -> WorkloadConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    unknown = set(raw) - CONFIG_KEYS
    missing = CONFIG_KEYS - set(raw)
    if unknown or missing:
        details = []
        if missing:
            details.append(f"missing: {', '.join(sorted(missing))}")
        if unknown:
            details.append(f"unknown: {', '.join(sorted(unknown))}")
        raise ValueError(f"invalid workload config {path} ({'; '.join(details)})")

    window_start = raw["window_start"]
    request_count = raw["request_count"]
    arrival_scale = raw["arrival_scale"]
    if isinstance(window_start, bool) or not isinstance(window_start, int):
        raise ValueError("window_start must be an integer")
    if isinstance(request_count, bool) or not isinstance(request_count, int):
        raise ValueError("request_count must be an integer")
    if isinstance(arrival_scale, bool) or not isinstance(arrival_scale, (int, float)):
        raise ValueError("arrival_scale must be a number")
    arrival_scale = float(arrival_scale)
    if window_start < 0:
        raise ValueError("window_start cannot be negative")
    if request_count < 2:
        raise ValueError("request_count must be at least two")
    if arrival_scale <= 0.0 or not math.isfinite(arrival_scale):
        raise ValueError("arrival_scale must be finite and positive")
    return WorkloadConfig(window_start, request_count, arrival_scale)


def _scale_label(value: float) -> str:
    return format(value, ".12g").replace(".", "p").replace("+", "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results/workloads/azure_conversation"),
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("benchmark_results/workloads/source"),
    )
    parser.add_argument("--source-csv", type=Path)
    parser.add_argument("--refresh-source", action="store_true")
    args = parser.parse_args()

    config = load_workload_config(args.config)
    source_path = args.source_csv or args.source_dir / SOURCE_FILENAME
    if args.source_csv is None:
        ensure_source(DATASET, source_path, refresh=args.refresh_source)
    else:
        expected = str(AZURE_LLM_SOURCES[DATASET]["sha256"])
        observed = file_sha256(source_path)
        if observed != expected:
            raise ValueError(
                f"--source-csv must be the pinned official trace: "
                f"expected {expected}, got {observed}"
            )

    output = args.output_dir / (
        f"azure_start{config.window_start}_n{config.request_count}_"
        f"scale{_scale_label(config.arrival_scale)}.jsonl"
    )
    convert_window(
        load_azure_csv(source_path),
        output,
        window_start=config.window_start,
        request_count=config.request_count,
        arrival_scale=config.arrival_scale,
    )
    print(f"Wrote {config.request_count} requests to {output}")


if __name__ == "__main__":
    main()
