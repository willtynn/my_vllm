#!/usr/bin/env python3
"""Convert one contiguous Azure Conversation window to timed replay JSONL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

AZURE_LLM_SOURCES = {
    "conversation": {
        "url": (
            "https://raw.githubusercontent.com/Azure/AzurePublicDataset/"
            "master/data/AzureLLMInferenceTrace_conv.csv"
        ),
        "sha256": "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8",
    },
}


@dataclass(frozen=True)
class AzureRequest:
    source_index: int
    timestamp: datetime
    prompt_tokens: int
    output_tokens: int


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_source(dataset: str, path: Path, *, refresh: bool = False) -> Path:
    """Download the official trace if needed and verify its pinned digest."""
    source = AZURE_LLM_SOURCES[dataset]
    expected_digest = str(source["sha256"])
    if path.is_file() and not refresh:
        observed_digest = file_sha256(path)
        if observed_digest != expected_digest:
            raise ValueError(
                f"Azure source digest mismatch for {path}: "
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
                "downloaded Azure source digest mismatch: "
                f"expected {expected_digest}, got {observed_digest}"
            )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_azure_csv(path: Path) -> list[AzureRequest]:
    rows: list[AzureRequest] = []
    with path.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        expected = {"TIMESTAMP", "ContextTokens", "GeneratedTokens"}
        if not expected.issubset(reader.fieldnames or []):
            raise ValueError(
                f"{path} does not have the Azure LLM schema; "
                f"expected columns {sorted(expected)}"
            )
        for source_index, row in enumerate(reader):
            try:
                request = AzureRequest(
                    source_index=source_index,
                    timestamp=datetime.fromisoformat(row["TIMESTAMP"]),
                    prompt_tokens=int(row["ContextTokens"]),
                    output_tokens=int(row["GeneratedTokens"]),
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid Azure row {source_index + 2}: {error}"
                ) from error
            if request.prompt_tokens <= 0 or request.output_tokens <= 0:
                raise ValueError(
                    f"Azure row {source_index + 2} has non-positive token length"
                )
            if rows and request.timestamp < rows[-1].timestamp:
                raise ValueError(
                    f"Azure timestamps are not ordered at row {source_index + 2}"
                )
            rows.append(request)
    if len(rows) < 2:
        raise ValueError("Azure trace must contain at least two requests")
    return rows


def convert_window(
    rows: list[AzureRequest],
    output: Path,
    *,
    window_start: int,
    request_count: int,
    arrival_scale: float,
) -> None:
    """Write a contiguous Azure window with one uniform time-axis scale.

    ``arrival_scale=2`` doubles the arrival rate by halving every relative
    timestamp. Request order and token lengths are preserved exactly.
    """
    if window_start < 0:
        raise ValueError("window_start cannot be negative")
    if request_count < 2 or window_start + request_count > len(rows):
        raise ValueError(
            f"requested rows [{window_start}, {window_start + request_count}) "
            f"exceed the {len(rows)}-row source"
        )
    if arrival_scale <= 0.0 or not math.isfinite(arrival_scale):
        raise ValueError("arrival_scale must be finite and positive")

    window = rows[window_start : window_start + request_count]
    source_start = window[0].timestamp
    arrivals = [
        (request.timestamp - source_start).total_seconds() / arrival_scale
        for request in window
    ]
    if arrivals[-1] <= 0.0:
        raise ValueError("selected Azure window has a non-positive time horizon")

    records = [
        {
            "at_s": round(at_s, 6),
            "request_id": f"azure-conversation-{request.source_index:06d}",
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
    parser.add_argument("input", type=Path, help="Official Azure Conversation CSV")
    parser.add_argument("output", type=Path, help="Output timed JSONL")
    parser.add_argument("--window-start", type=int, required=True)
    parser.add_argument("--request-count", type=int, required=True)
    parser.add_argument("--arrival-scale", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_window(
        load_azure_csv(args.input),
        args.output,
        window_start=args.window_start,
        request_count=args.request_count,
        arrival_scale=args.arrival_scale,
    )
    print(f"Wrote {args.request_count} requests to {args.output}")
