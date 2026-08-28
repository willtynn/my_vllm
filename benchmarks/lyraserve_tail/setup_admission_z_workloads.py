#!/usr/bin/env python3
"""Build capacity-scaled mixed workloads from Azure Conversation trace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from convert_azure_llm_trace import (
    AZURE_LLM_SOURCES,
    convert_window,
    ensure_source,
    load_azure_csv,
)

DATASET = "conversation"
SOURCE_FILENAME = "AzureLLMInferenceTrace_conv.csv"


def _load_capacity_profile(path: Path) -> dict[str, object]:
    profile = json.loads(path.read_text(encoding="utf-8"))
    try:
        capacity = float(profile["capacity"]["saturation_output_tokens_per_s"])
        max_model_len = int(profile["engine"]["max_model_len"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid capacity profile {path}: {error}") from error
    if capacity <= 0.0 or max_model_len < 2:
        raise ValueError(f"invalid capacity values in {path}")
    return profile


def _factor_label(value: float) -> str:
    return f"rho{value:g}".replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument(
        "--source-csv",
        type=Path,
        help="Use an already downloaded official conversation CSV",
    )
    parser.add_argument(
        "--refresh-source",
        action="store_true",
        help="Redownload and revalidate the pinned official CSV",
    )
    parser.add_argument("--capacity-profile", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=5700)
    parser.add_argument("--requests", type=int, default=3000)
    parser.add_argument("--warmup-requests", type=int, default=300)
    parser.add_argument(
        "--load-factor",
        type=float,
        action="append",
        help=(
            "Mean offered output-token load as a fraction of measured capacity; "
            "repeat for multiple load points (default: 0.9)."
        ),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile = _load_capacity_profile(args.capacity_profile)
    load_factors = args.load_factor or [0.9]
    if any(value <= 0.0 for value in load_factors):
        parser.error("--load-factor values must be positive")
    saturation_tps = float(
        profile["capacity"]["saturation_output_tokens_per_s"]
    )
    max_model_len = int(profile["engine"]["max_model_len"])

    source_path = args.source_csv or args.source_dir / SOURCE_FILENAME
    if args.source_csv is None:
        ensure_source(DATASET, source_path, refresh=args.refresh_source)
    else:
        expected = str(AZURE_LLM_SOURCES[DATASET]["sha256"])
        from convert_azure_llm_trace import file_sha256

        observed = file_sha256(source_path)
        if observed != expected:
            raise ValueError(
                f"--source-csv must be the pinned official trace: expected "
                f"{expected}, got {observed}"
            )
    source_rows = load_azure_csv(source_path)

    traces = []
    for load_factor in load_factors:
        factor_label = _factor_label(load_factor)
        label = f"azure_conversation_{factor_label}"
        trace_path = args.output_dir / f"{label}.jsonl"
        trace_manifest = convert_window(
            source_rows,
            trace_path,
            dataset=DATASET,
            source_path=source_path,
            start_index=args.start_index,
            requests=args.requests,
            warmup_requests=args.warmup_requests,
            max_model_len=max_model_len,
            target_output_tokens_per_s=load_factor * saturation_tps,
        )
        traces.append(
            {
                "label": label,
                "path": str(trace_path.resolve()),
                "manifest": str(trace_path.with_suffix(".manifest.json").resolve()),
                "load_factor": load_factor,
                "trace_summary": trace_manifest,
            }
        )

    suite = {
        "schema_version": 3,
        "workload_type": "azure_conversation",
        "capacity_profile": str(args.capacity_profile.resolve()),
        "capacity_profile_id": profile.get("profile_id"),
        "profile": {
            "model": profile.get("model", {}),
            "hardware": profile.get("hardware", {}),
            "engine": profile.get("engine", {}),
        },
        "workload_methodology": {
            "source": "Azure LLM Inference Trace 2023/Conversation",
            "source_url": AZURE_LLM_SOURCES[DATASET]["url"],
            "source_sha256": AZURE_LLM_SOURCES[DATASET]["sha256"],
            "selection": (
                f"contiguous rows starting at zero-based index {args.start_index}"
            ),
            "transform": (
                "uniformly scale all relative timestamps to the requested mean "
                "output-token rate; preserve request order, relative burst shape, "
                "and each request's input/output lengths"
            ),
            "model_length_policy": (
                "preserve output length and clamp only context length when the "
                "published request exceeds max_model_len"
            ),
            "request_policy": "one mixed contiguous conversation window",
        },
        "requests": args.requests,
        "warmup_discard": args.warmup_requests,
        "saturation_output_tokens_per_s": saturation_tps,
        "traces": traces,
    }
    suite_path = args.output_dir / "suite_manifest.json"
    suite_path.write_text(
        json.dumps(suite, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {suite_path}")


if __name__ == "__main__":
    main()
