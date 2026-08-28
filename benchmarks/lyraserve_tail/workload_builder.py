"""Utilities shared by mixed-trace capacity calibration."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ContentRecord:
    prompt_tokens: int
    output_tokens: int
    source_request_id: str


def stable_seed(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def load_content_pool(
    path: Path,
    max_model_len: int,
) -> list[ContentRecord]:
    records: list[ContentRecord] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                prompt_tokens = int(item["prompt_tokens"])
                output_tokens = int(item["output_tokens"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid content record {path}:{line_number}: {error}"
                ) from error
            if prompt_tokens <= 0 or output_tokens <= 0:
                continue
            if prompt_tokens + output_tokens > max_model_len:
                continue
            records.append(
                ContentRecord(
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                    source_request_id=str(
                        item.get("request_id", f"{path.stem}-{line_number}")
                    ),
                )
            )
    if not records:
        raise ValueError(
            f"no usable records in {path} for max_model_len={max_model_len}"
        )
    return records


def sample_content_stream(
    content_pool: list[ContentRecord],
    n_requests: int,
    seed: int,
) -> list[ContentRecord]:
    """Sample one deterministic stream from an already mixed source trace."""
    if n_requests <= 0:
        raise ValueError("n_requests must be positive")
    rng = random.Random(stable_seed(seed, "content-sampling"))
    return [content_pool[rng.randrange(len(content_pool))] for _ in range(n_requests)]


def poisson_arrivals(n_requests: int, qps: float, seed: int) -> list[float]:
    if qps <= 0.0 or not math.isfinite(qps):
        raise ValueError("qps must be finite and positive")
    rng = random.Random(stable_seed(seed, "poisson-arrivals"))
    arrivals = [0.0]
    for _ in range(1, n_requests):
        arrivals.append(arrivals[-1] + rng.expovariate(qps))
    return arrivals


def statistics_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def write_trace(
    output_path: Path,
    label: str,
    content: list[ContentRecord],
    arrivals: list[float],
    warmup_discard: int,
) -> dict[str, Any]:
    if len(content) != len(arrivals):
        raise ValueError("content and arrivals must have equal length")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for index, (record, at_s) in enumerate(zip(content, arrivals)):
            item = {
                "at_s": at_s,
                "request_id": f"{label}-{index:08d}",
                "prompt_tokens": record.prompt_tokens,
                "output_tokens": record.output_tokens,
                "source_request_id": record.source_request_id,
                "warmup": index < warmup_discard,
            }
            output.write(json.dumps(item, sort_keys=True) + "\n")
    duration_s = arrivals[-1] if arrivals else 0.0
    mean_output_tokens = statistics_mean(
        [float(record.output_tokens) for record in content]
    )
    return {
        "requests": len(content),
        "warmup_discard": min(warmup_discard, len(content)),
        "duration_s": duration_s,
        "actual_qps": (
            (len(content) - 1) / duration_s if duration_s > 0.0 else math.nan
        ),
        "mean_prompt_tokens": statistics_mean(
            [float(record.prompt_tokens) for record in content]
        ),
        "mean_output_tokens": mean_output_tokens,
    }


def canonical_profile_id(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
