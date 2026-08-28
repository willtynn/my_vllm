#!/usr/bin/env python3
"""Build a mixed dynamic replay trace from a contiguous BurstGPT window."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO


@dataclass
class ConversionStats:
    rows_read: int = 0
    rows_written: int = 0
    failures_dropped: int = 0
    oversized_dropped: int = 0
    filtered_dropped: int = 0
    arrival_scale: float = 1.0
    original_output_tokens_per_s: float | None = None
    target_output_tokens_per_s: float | None = None


def _positive_int(row: dict[str, str], column: str) -> int:
    value = int(float(row[column]))
    if value < 0:
        raise ValueError(f"{column} must be non-negative, got {value}")
    return value


def convert_rows(
    rows: Iterable[dict[str, str]],
    output: TextIO,
    *,
    start_timestamp: float | None = None,
    duration_s: float | None = None,
    arrival_scale: float = 1.0,
    target_output_tokens_per_s: float | None = None,
    max_requests: int | None = None,
    max_model_len: int | None = None,
    models: set[str] | None = None,
    log_types: set[str] | None = None,
) -> ConversionStats:
    """Write valid requests while preserving their original arrival spacing.

    ``arrival_scale`` greater than one accelerates the trace. Output lengths
    remain available only so the replay client can generate the recorded number
    of tokens; the online scheduler does not inspect future output length.
    """
    if arrival_scale <= 0.0 or not math.isfinite(arrival_scale):
        raise ValueError("arrival_scale must be finite and positive")
    if target_output_tokens_per_s is not None and (
        target_output_tokens_per_s <= 0.0
        or not math.isfinite(target_output_tokens_per_s)
    ):
        raise ValueError("target_output_tokens_per_s must be finite and positive")
    if duration_s is not None and duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    if max_requests is not None and max_requests <= 0:
        raise ValueError("max_requests must be positive")

    stats = ConversionStats()
    window_start = start_timestamp
    accepted: list[tuple[float, int, int, int]] = []
    for row_number, row in enumerate(rows, 2):
        stats.rows_read += 1
        try:
            timestamp = float(row["Timestamp"])
            model = row["Model"].strip()
            log_type = row["Log Type"].strip()
            prompt_tokens = _positive_int(row, "Request tokens")
            output_tokens = _positive_int(row, "Response tokens")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid BurstGPT row {row_number}: {error}") from error

        if window_start is None:
            window_start = timestamp
        if timestamp < window_start:
            continue
        if duration_s is not None and timestamp >= window_start + duration_s:
            break
        if models and model not in models:
            stats.filtered_dropped += 1
            continue
        if log_types and log_type not in log_types:
            stats.filtered_dropped += 1
            continue
        if prompt_tokens <= 0 or output_tokens <= 0:
            stats.failures_dropped += 1
            continue
        if max_model_len is not None and prompt_tokens + output_tokens > max_model_len:
            stats.oversized_dropped += 1
            continue

        accepted.append((timestamp, row_number, prompt_tokens, output_tokens))
        stats.rows_written += 1
        if max_requests is not None and stats.rows_written >= max_requests:
            break

    if target_output_tokens_per_s is not None:
        if len(accepted) < 2 or window_start is None:
            raise ValueError("capacity scaling needs at least two accepted requests")
        original_horizon_s = accepted[-1][0] - window_start
        if original_horizon_s <= 0.0:
            raise ValueError("selected BurstGPT window has a non-positive horizon")
        original_output_tps = (
            sum(item[3] for item in accepted) / original_horizon_s
        )
        arrival_scale = target_output_tokens_per_s / original_output_tps
        stats.original_output_tokens_per_s = original_output_tps
        stats.target_output_tokens_per_s = target_output_tokens_per_s
    stats.arrival_scale = arrival_scale

    for timestamp, row_number, prompt_tokens, output_tokens in accepted:
        request_id = f"burstgpt-{row_number - 1:09d}"
        record = {
            "at_s": (timestamp - window_start) / arrival_scale,
            "request_id": request_id,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
        }
        output.write(json.dumps(record, sort_keys=True) + "\n")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="BurstGPT CSV file")
    parser.add_argument("output", type=Path, help="Output JSONL trace")
    parser.add_argument(
        "--start-timestamp",
        type=float,
        help="Raw BurstGPT timestamp at which the contiguous window starts",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        help="Duration of the raw contiguous window before arrival scaling",
    )
    parser.add_argument(
        "--arrival-scale",
        type=float,
        default=None,
        help="Arrival-rate multiplier; 2.0 replays timestamps twice as fast",
    )
    parser.add_argument(
        "--capacity-profile",
        type=Path,
        help="Scale mean output-token load from this GPU/model capacity profile.",
    )
    parser.add_argument(
        "--load-factor",
        type=float,
        default=0.9,
        help="Target fraction of measured capacity (default: 0.9).",
    )
    parser.add_argument("--max-requests", type=int)
    parser.add_argument(
        "--max-model-len",
        type=int,
        help="Drop requests whose prompt plus response exceeds this limit",
    )
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--log-type", action="append", dest="log_types")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.capacity_profile is not None and args.arrival_scale is not None:
        raise ValueError("use either --capacity-profile or --arrival-scale, not both")
    target_output_tps = None
    if args.capacity_profile is not None:
        profile = json.loads(args.capacity_profile.read_text(encoding="utf-8"))
        try:
            saturation_tps = float(
                profile["capacity"]["saturation_output_tokens_per_s"]
            )
            profiled_max_model_len = int(profile["engine"]["max_model_len"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"invalid capacity profile {args.capacity_profile}: {error}"
            ) from error
        if args.load_factor <= 0.0:
            raise ValueError("--load-factor must be positive")
        target_output_tps = args.load_factor * saturation_tps
        if args.max_model_len is None:
            args.max_model_len = profiled_max_model_len
        elif args.max_model_len != profiled_max_model_len:
            raise ValueError(
                f"--max-model-len={args.max_model_len} differs from capacity "
                f"profile value {profiled_max_model_len}"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input.open(encoding="utf-8-sig", newline="") as input_file,
        args.output.open("w", encoding="utf-8") as output_file,
    ):
        stats = convert_rows(
            csv.DictReader(input_file),
            output_file,
            start_timestamp=args.start_timestamp,
            duration_s=args.duration_s,
            arrival_scale=args.arrival_scale or 1.0,
            target_output_tokens_per_s=target_output_tps,
            max_requests=args.max_requests,
            max_model_len=args.max_model_len,
            models=set(args.models) if args.models else None,
            log_types=set(args.log_types) if args.log_types else None,
        )
    print(json.dumps(stats.__dict__, indent=2, sort_keys=True))
    print(f"Wrote {stats.rows_written} requests to {args.output}")


if __name__ == "__main__":
    main()
