#!/usr/bin/env python3
"""Generate controlled prompt/output length sweeps from one timed trace."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class LengthSweepConfig:
    source_trace: Path
    output_dir: Path
    warmup_requests: int
    max_model_len: int
    baseline_prompt_tokens: int
    baseline_output_tokens: int
    input_prompt_tokens: tuple[int, ...]
    output_output_tokens: tuple[int, ...]


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _token_values(value: Any, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    values = tuple(
        _positive_int(item, f"{name}[{index}]") for index, item in enumerate(value)
    )
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates")
    return values


def load_length_sweep_config(path: Path) -> LengthSweepConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    if raw.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")

    baseline = raw.get("baseline")
    input_sweep = raw.get("input_sweep")
    output_sweep = raw.get("output_sweep")
    if not isinstance(baseline, dict):
        raise ValueError("baseline must be a mapping")
    if not isinstance(input_sweep, dict):
        raise ValueError("input_sweep must be a mapping")
    if not isinstance(output_sweep, dict):
        raise ValueError("output_sweep must be a mapping")

    config = LengthSweepConfig(
        source_trace=Path(raw["source_trace"]),
        output_dir=Path(raw["output_dir"]),
        warmup_requests=_positive_int(raw["warmup_requests"], "warmup_requests"),
        max_model_len=_positive_int(raw["max_model_len"], "max_model_len"),
        baseline_prompt_tokens=_positive_int(
            baseline["prompt_tokens"], "baseline.prompt_tokens"
        ),
        baseline_output_tokens=_positive_int(
            baseline["output_tokens"], "baseline.output_tokens"
        ),
        input_prompt_tokens=_token_values(
            input_sweep["prompt_tokens"], "input_sweep.prompt_tokens"
        ),
        output_output_tokens=_token_values(
            output_sweep["output_tokens"], "output_sweep.output_tokens"
        ),
    )
    variants = (
        (config.baseline_prompt_tokens, config.baseline_output_tokens),
        *(
            (prompt_tokens, config.baseline_output_tokens)
            for prompt_tokens in config.input_prompt_tokens
        ),
        *(
            (config.baseline_prompt_tokens, output_tokens)
            for output_tokens in config.output_output_tokens
        ),
    )
    for prompt_tokens, output_tokens in variants:
        if prompt_tokens + output_tokens > config.max_model_len:
            raise ValueError(
                f"prompt_tokens={prompt_tokens} + output_tokens={output_tokens} "
                f"exceeds max_model_len={config.max_model_len}"
            )
    if config.baseline_prompt_tokens in config.input_prompt_tokens:
        raise ValueError("input_sweep must not repeat baseline.prompt_tokens")
    if config.baseline_output_tokens in config.output_output_tokens:
        raise ValueError("output_sweep must not repeat baseline.output_tokens")
    return config


def load_source_trace(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            try:
                record = json.loads(line)
                at_s = float(record["at_s"])
                request_id = str(record["request_id"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"invalid source trace line {line_number}: {error}") from error
            if not math.isfinite(at_s) or at_s < 0.0:
                raise ValueError(f"invalid at_s on source trace line {line_number}")
            if records and at_s < float(records[-1]["at_s"]):
                raise ValueError("source trace arrivals must be non-decreasing")
            records.append({"at_s": at_s, "request_id": request_id})
    if len(records) < 2:
        raise ValueError("source trace must contain at least two requests")
    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trace_label(sweep: str, prompt_tokens: int, output_tokens: int) -> str:
    return f"{sweep}_p{prompt_tokens:04d}_o{output_tokens:04d}"


def _write_trace(
    source_records: list[dict[str, Any]],
    output_path: Path,
    prompt_tokens: int,
    output_tokens: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".partial")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        for source in source_records:
            output_file.write(
                json.dumps(
                    {
                        "at_s": source["at_s"],
                        "output_tokens": output_tokens,
                        "prompt_tokens": prompt_tokens,
                        "request_id": source["request_id"],
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    temporary_path.replace(output_path)


def generate_length_sweep_workloads(
    config: LengthSweepConfig,
    *,
    output_dir: Path | None = None,
) -> Path:
    source_records = load_source_trace(config.source_trace)
    if config.warmup_requests >= len(source_records):
        raise ValueError("warmup_requests must be smaller than the source trace")
    destination = output_dir or config.output_dir
    destination.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "baseline",
            config.baseline_prompt_tokens,
            config.baseline_output_tokens,
            "baseline",
            config.baseline_prompt_tokens,
        )
    ]
    specs.extend(
        (
            "input",
            prompt_tokens,
            config.baseline_output_tokens,
            "prompt_tokens",
            prompt_tokens,
        )
        for prompt_tokens in config.input_prompt_tokens
    )
    specs.extend(
        (
            "output",
            config.baseline_prompt_tokens,
            output_tokens,
            "output_tokens",
            output_tokens,
        )
        for output_tokens in config.output_output_tokens
    )

    traces: list[dict[str, Any]] = []
    for sweep, prompt_tokens, output_tokens, variable, value in specs:
        label = _trace_label(sweep, prompt_tokens, output_tokens)
        output_path = destination / f"{label}.jsonl"
        _write_trace(source_records, output_path, prompt_tokens, output_tokens)
        traces.append(
            {
                "label": label,
                "path": str(output_path.resolve()),
                "sha256": _sha256(output_path),
                "sweep": sweep,
                "variable": variable,
                "value": value,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
            }
        )

    manifest = {
        "schema_version": 1,
        "experiment": "controlled_length_sweep",
        "source_trace": str(config.source_trace.resolve()),
        "source_sha256": _sha256(config.source_trace),
        "request_count": len(source_records),
        "warmup_requests": config.warmup_requests,
        "measured_requests": len(source_records) - config.warmup_requests,
        "arrival_span_s": source_records[-1]["at_s"] - source_records[0]["at_s"],
        "arrival_times_preserved": True,
        "max_model_len": config.max_model_len,
        "baseline": {
            "prompt_tokens": config.baseline_prompt_tokens,
            "output_tokens": config.baseline_output_tokens,
        },
        "traces": traces,
    }
    manifest_path = destination / "manifest.json"
    temporary_manifest = destination / "manifest.json.partial"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override output_dir from the workload configuration.",
    )
    args = parser.parse_args()
    config = load_length_sweep_config(args.config)
    manifest_path = generate_length_sweep_workloads(
        config,
        output_dir=args.output_dir,
    )
    print(f"Wrote controlled length sweep to {manifest_path.parent}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
