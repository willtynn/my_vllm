#!/usr/bin/env python3
"""Generate and run the controlled prompt/output length threshold sweep."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

try:
    from .analyze_length_sweep_results import analyze
    from .generate_length_sweep_workloads import (
        generate_length_sweep_workloads,
        load_length_sweep_config,
    )
except ImportError:
    from analyze_length_sweep_results import analyze
    from generate_length_sweep_workloads import (
        generate_length_sweep_workloads,
        load_length_sweep_config,
    )

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_WORKLOAD_CONFIG = SCRIPT_DIR / "length_sweep_workload_4090.yaml"
DEFAULT_RUNNER_CONFIG = SCRIPT_DIR / "f1_length_sweep_4090.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmark_results/4090/f1_length_sweep_075g"


def _runner_command(
    runner_config: Path,
    workload_manifest: Path,
    output_dir: Path,
    repetitions: int | None,
    dry_run: bool,
) -> list[str]:
    workload = json.loads(workload_manifest.read_text(encoding="utf-8"))
    command = [
        sys.executable,
        str(SCRIPT_DIR / "run_f1_baselines.py"),
        "--config",
        str(runner_config),
        "--output-dir",
        str(output_dir),
    ]
    if repetitions is not None:
        command.extend(("--repetitions", str(repetitions)))
    for trace in workload["traces"]:
        command.extend(("--trace", f"{trace['label']}={trace['path']}"))
    if dry_run:
        command.append("--dry-run")
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workload-config",
        type=Path,
        default=DEFAULT_WORKLOAD_CONFIG,
    )
    parser.add_argument(
        "--runner-config",
        type=Path,
        default=DEFAULT_RUNNER_CONFIG,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--repetitions",
        type=int,
        help=(
            "Override the runner config. Start with 1, then rerun with 3; "
            "completed repeat_001 results are reused."
        ),
    )
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-analyze", action="store_true")
    parser.add_argument(
        "--objective",
        choices=(
            "output_throughput",
            "makespan",
            "mean_latency",
            "p95_latency",
        ),
        default="output_throughput",
    )
    args = parser.parse_args()
    if args.repetitions is not None and args.repetitions < 1:
        parser.error("--repetitions must be at least one")
    if args.generate_only and args.analyze_only:
        parser.error("--generate-only and --analyze-only are mutually exclusive")

    workload_config = load_length_sweep_config(args.workload_config)
    workload_manifest = workload_config.output_dir / "manifest.json"
    if not args.analyze_only:
        workload_manifest = generate_length_sweep_workloads(workload_config)
        print(f"Generated workloads: {workload_manifest}", flush=True)
    elif not workload_manifest.is_file():
        parser.error(f"workload manifest does not exist: {workload_manifest}")

    if args.generate_only:
        return

    result_manifest = args.output_dir / "manifest.json"
    if not args.analyze_only:
        command = _runner_command(
            args.runner_config,
            workload_manifest,
            args.output_dir,
            args.repetitions,
            args.dry_run,
        )
        subprocess.run(command, check=True)
        if args.dry_run:
            return

    if args.no_analyze:
        return
    if not result_manifest.is_file():
        parser.error(f"result manifest does not exist: {result_manifest}")
    analyze(
        result_manifest,
        workload_manifest,
        args.runner_config,
        args.output_dir / "length_sweep_summary.csv",
        args.objective,
    )


if __name__ == "__main__":
    main()
