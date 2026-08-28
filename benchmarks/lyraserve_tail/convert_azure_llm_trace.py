#!/usr/bin/env python3
"""Convert an Azure LLM inference trace window to timed replay JSONL.

The converter preserves the order, relative arrival gaps, input lengths, and
output lengths from one contiguous Azure window.  A single global arrival-rate
multiplier may be applied, matching the trace-scaling methodology used by
UniBoost while retaining the original burst shape.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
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


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    return ordered[max(math.ceil(quantile * len(ordered)) - 1, 0)]


def _rate_summary(
    arrivals: list[float], work: list[int], bucket_s: float
) -> dict[str, float | int]:
    horizon = arrivals[-1]
    # Do not treat a short trailing partial bucket as a full bucket: that would
    # manufacture an artificial low-load phase.  Very short smoke traces use
    # their complete horizon as one descriptive bucket instead.
    bucket_count = math.floor(horizon / bucket_s)
    effective_bucket_s = bucket_s
    if bucket_count == 0:
        bucket_count = 1
        effective_bucket_s = horizon
    bucket_work = [0] * bucket_count
    for at_s, value in zip(arrivals, work):
        index = int(at_s / effective_bucket_s)
        if index >= bucket_count:
            continue
        bucket_work[index] += value
    rates = [value / effective_bucket_s for value in bucket_work]
    mean_rate = statistics.fmean(rates)
    return {
        "bucket_s": effective_bucket_s,
        "buckets": bucket_count,
        "covered_horizon_s": bucket_count * effective_bucket_s,
        "mean": mean_rate,
        "p10": percentile(rates, 0.10),
        "p50": percentile(rates, 0.50),
        "p90": percentile(rates, 0.90),
        "max": max(rates),
        "coefficient_of_variation": (
            statistics.pstdev(rates) / mean_rate if mean_rate > 0.0 else math.nan
        ),
    }


def convert_window(
    rows: list[AzureRequest],
    output: Path,
    *,
    dataset: str,
    source_path: Path,
    start_index: int,
    requests: int,
    warmup_requests: int,
    max_model_len: int,
    target_output_tokens_per_s: float,
) -> dict[str, object]:
    """Write one contiguous, uniformly time-scaled Azure trace window."""
    if start_index < 0:
        raise ValueError("start_index cannot be negative")
    if requests < 2 or start_index + requests > len(rows):
        raise ValueError(
            f"requested rows [{start_index}, {start_index + requests}) exceed "
            f"the {len(rows)}-row source"
        )
    if not 0 <= warmup_requests < requests:
        raise ValueError("warmup_requests must be in [0, requests)")
    if max_model_len < 2:
        raise ValueError("max_model_len must be at least two")
    if target_output_tokens_per_s <= 0.0 or not math.isfinite(
        target_output_tokens_per_s
    ):
        raise ValueError("target_output_tokens_per_s must be finite and positive")

    window = rows[start_index : start_index + requests]
    source_start = window[0].timestamp
    original_arrivals = [
        (request.timestamp - source_start).total_seconds() for request in window
    ]
    original_horizon_s = original_arrivals[-1]
    if original_horizon_s <= 0.0:
        raise ValueError("selected Azure window has a non-positive time horizon")
    output_tokens = [request.output_tokens for request in window]
    original_output_rate = sum(output_tokens) / original_horizon_s
    arrival_rate_multiplier = target_output_tokens_per_s / original_output_rate
    arrivals = [value / arrival_rate_multiplier for value in original_arrivals]

    records: list[dict[str, object]] = []
    prompts_clamped = 0
    prompt_tokens: list[int] = []
    for index, (request, at_s) in enumerate(zip(window, arrivals)):
        if request.output_tokens >= max_model_len:
            raise ValueError(
                f"source row {request.source_index} has {request.output_tokens} "
                f"output tokens, incompatible with max_model_len={max_model_len}"
            )
        replay_prompt_tokens = min(
            request.prompt_tokens,
            max_model_len - request.output_tokens,
        )
        prompts_clamped += replay_prompt_tokens != request.prompt_tokens
        prompt_tokens.append(replay_prompt_tokens)
        record: dict[str, object] = {
            "at_s": round(at_s, 6),
            "request_id": f"azure-{dataset}-{request.source_index:06d}",
            "prompt_tokens": replay_prompt_tokens,
            "output_tokens": request.output_tokens,
            "class": f"azure_{dataset}",
            "warmup": index < warmup_requests,
        }
        if replay_prompt_tokens != request.prompt_tokens:
            record["source_prompt_tokens"] = request.prompt_tokens
        records.append(record)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    replay_horizon_s = arrivals[-1]
    gaps = [right - left for left, right in zip(arrivals, arrivals[1:])]
    manifest: dict[str, object] = {
        "schema_version": 1,
        "trace": str(output.resolve()),
        "dataset": f"Azure LLM Inference Trace 2023/{dataset}",
        "source": {
            "path": str(source_path.resolve()),
            "url": AZURE_LLM_SOURCES[dataset]["url"],
            "sha256": file_sha256(source_path),
            "license": "CC-BY",
            "source_start_index": start_index,
            "source_end_index_exclusive": start_index + requests,
            "source_start_timestamp": source_start.isoformat(),
            "source_end_timestamp": window[-1].timestamp.isoformat(),
        },
        "requests": requests,
        "warmup_requests": warmup_requests,
        "max_model_len": max_model_len,
        "prompts_clamped_for_model_len": prompts_clamped,
        "time_transform": {
            "kind": "uniform_arrival_rate_scaling",
            "arrival_rate_multiplier": arrival_rate_multiplier,
            "original_horizon_s": original_horizon_s,
            "replay_horizon_s": replay_horizon_s,
            "original_mean_qps": (requests - 1) / original_horizon_s,
            "replay_mean_qps": (requests - 1) / replay_horizon_s,
            "original_output_tokens_per_s": original_output_rate,
            "target_output_tokens_per_s": target_output_tokens_per_s,
        },
        "token_lengths": {
            "prompt_mean": statistics.fmean(prompt_tokens),
            "prompt_p50": percentile([float(v) for v in prompt_tokens], 0.50),
            "prompt_p95": percentile([float(v) for v in prompt_tokens], 0.95),
            "prompt_max": max(prompt_tokens),
            "output_mean": statistics.fmean(output_tokens),
            "output_p50": percentile([float(v) for v in output_tokens], 0.50),
            "output_p95": percentile([float(v) for v in output_tokens], 0.95),
            "output_max": max(output_tokens),
        },
        "arrival_gaps_s": {
            "p50": percentile(gaps, 0.50),
            "p95": percentile(gaps, 0.95),
            "max": max(gaps),
        },
        "dynamic_load": {
            "request_rate_10s": _rate_summary(arrivals, [1] * len(arrivals), 10.0),
            "output_token_rate_10s": _rate_summary(arrivals, output_tokens, 10.0),
            "output_token_rate_30s": _rate_summary(arrivals, output_tokens, 30.0),
        },
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Official Azure LLM CSV")
    parser.add_argument("output", type=Path, help="Output timed JSONL")
    parser.add_argument("--dataset", choices=("conversation",), default="conversation")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--warmup-requests", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--target-output-tps", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = convert_window(
        load_azure_csv(args.input),
        args.output,
        dataset=args.dataset,
        source_path=args.input,
        start_index=args.start_index,
        requests=args.requests,
        warmup_requests=args.warmup_requests,
        max_model_len=args.max_model_len,
        target_output_tokens_per_s=args.target_output_tps,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
