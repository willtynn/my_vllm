#!/usr/bin/env python3
"""Convert one contiguous BurstGPT GPT-4 window to timed replay JSONL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BURSTGPT_SOURCES = {
    "gpt4": {
        "url": (
            "https://github.com/HPMLL/BurstGPT/releases/download/v1.1/"
            "BurstGPT_without_fails_2.csv"
        ),
        "sha256": (
            "56193aa9b2bb26128ded43d2d29a960d"
            "f6bf5af062bcfc9b005f3fcaa4e6e501"
        ),
    },
}


@dataclass(frozen=True)
class BurstGPTRequest:
    source_index: int
    timestamp_s: float
    prompt_tokens: int
    output_tokens: int


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_source(dataset: str, path: Path, *, refresh: bool = False) -> Path:
    """Download the official BurstGPT trace if needed and verify its digest."""
    source = BURSTGPT_SOURCES[dataset]
    expected_digest = str(source["sha256"])
    if path.is_file() and not refresh:
        observed_digest = file_sha256(path)
        if observed_digest != expected_digest:
            raise ValueError(
                f"BurstGPT source digest mismatch for {path}: "
                f"expected {expected_digest}, got {observed_digest}"
            )
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".download")
    try:
        urllib.request.urlretrieve(str(source["url"]), temporary_path)
        observed_digest = file_sha256(temporary_path)
        if observed_digest != expected_digest:
            raise ValueError(
                "downloaded BurstGPT source digest mismatch: "
                f"expected {expected_digest}, got {observed_digest}"
            )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_burstgpt_csv(path: Path) -> list[BurstGPTRequest]:
    """Load successful GPT-4 requests, preserving their source order."""
    rows: list[BurstGPTRequest] = []
    previous_timestamp: float | None = None
    with path.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        expected = {"Timestamp", "Model", "Request tokens", "Response tokens"}
        if not expected.issubset(reader.fieldnames or []):
            raise ValueError(
                f"{path} does not have the BurstGPT schema; "
                f"expected columns {sorted(expected)}"
            )
        for source_index, row in enumerate(reader):
            # A caller-provided source may intentionally be a prefix and can
            # end with an incomplete irrelevant row while it is being copied.
            # Only GPT-4 rows participate in this workload.
            if row.get("Model") != "GPT-4":
                continue
            try:
                timestamp_s = float(row["Timestamp"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid BurstGPT row {source_index + 2}: {error}"
                ) from error
            if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
                raise ValueError(
                    f"BurstGPT row {source_index + 2} has an invalid timestamp"
                )
            if previous_timestamp is not None and timestamp_s < previous_timestamp:
                raise ValueError(
                    f"BurstGPT timestamps are not ordered at row {source_index + 2}"
                )
            previous_timestamp = timestamp_s
            try:
                prompt_tokens = int(row["Request tokens"])
                output_tokens = int(row["Response tokens"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid BurstGPT row {source_index + 2}: {error}"
                ) from error
            # Match vLLM's BurstGPT dataset policy: failed requests have a
            # non-positive response length and are not replayed.
            if output_tokens <= 0:
                continue
            if prompt_tokens <= 0:
                raise ValueError(
                    f"BurstGPT row {source_index + 2} has a non-positive "
                    "request length"
                )
            rows.append(
                BurstGPTRequest(
                    source_index=source_index,
                    timestamp_s=timestamp_s,
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                )
            )
    if len(rows) < 2:
        raise ValueError(
            "BurstGPT trace must contain at least two valid GPT-4 requests"
        )
    return rows


def convert_window(
    rows: list[BurstGPTRequest],
    output: Path,
    *,
    window_start: int,
    request_count: int,
    arrival_scale: float,
) -> None:
    """Write a contiguous filtered GPT-4 window with one time-axis scale.

    ``arrival_scale=2`` doubles the arrival rate by halving every relative
    timestamp. Request order and token lengths are preserved exactly.
    """
    if window_start < 0:
        raise ValueError("window_start cannot be negative")
    if request_count < 2 or window_start + request_count > len(rows):
        raise ValueError(
            f"requested rows [{window_start}, {window_start + request_count}) "
            f"exceed the {len(rows)}-request filtered GPT-4 source"
        )
    if arrival_scale <= 0.0 or not math.isfinite(arrival_scale):
        raise ValueError("arrival_scale must be finite and positive")

    window = rows[window_start : window_start + request_count]
    source_start = window[0].timestamp_s
    arrivals = [
        (request.timestamp_s - source_start) / arrival_scale for request in window
    ]
    if arrivals[-1] <= 0.0:
        raise ValueError("selected BurstGPT window has a non-positive time horizon")

    records = [
        {
            "at_s": round(at_s, 6),
            "request_id": f"burstgpt-gpt4-{request.source_index:07d}",
            "prompt_tokens": request.prompt_tokens,
            "output_tokens": request.output_tokens,
        }
        for request, at_s in zip(window, arrivals)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Official BurstGPT CSV")
    parser.add_argument("output", type=Path, help="Output timed JSONL")
    parser.add_argument("--window-start", type=int, required=True)
    parser.add_argument("--request-count", type=int, required=True)
    parser.add_argument("--arrival-scale", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_window(
        load_burstgpt_csv(args.input),
        args.output,
        window_start=args.window_start,
        request_count=args.request_count,
        arrival_scale=args.arrival_scale,
    )
    print(f"Wrote {args.request_count} requests to {args.output}")


if __name__ == "__main__":
    main()
