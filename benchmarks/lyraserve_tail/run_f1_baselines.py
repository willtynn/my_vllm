#!/usr/bin/env python3
"""Run configured F1 treatments serially with resumable repetitions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

try:
    from .experiment_runner import load_config, result_is_complete, run_trace
except ImportError:
    from experiment_runner import load_config, result_is_complete, run_trace


def _trace_spec(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, raw_path = value.split("=", 1)
    else:
        raw_path = value
        label = Path(value).stem
    if not label or not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
        raise argparse.ArgumentTypeError(
            "trace labels must contain only letters, digits, '.', '_' or '-'"
        )
    return label, Path(raw_path)


def _execution_fingerprint(
    config: dict[str, Any], treatments: list[str] | None = None
) -> str:
    selected_treatments = (
        config["treatments"]
        if treatments is None
        else {name: config["treatments"][name] for name in treatments}
    )
    execution = {
        "model": config["model"],
        "server": config["server"],
        "replay": config["replay"],
        "treatments": selected_treatments,
    }
    canonical = json.dumps(execution, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (record["trace_label"], record["treatment"])
        grouped.setdefault(key, []).append(record)

    aggregate: dict[str, Any] = {}
    for (trace_label, treatment), group in grouped.items():
        treatment_summary: dict[str, Any] = {}
        for section in ("summary", "attribution", "z_stability"):
            metric_names = {
                name for record in group for name in record.get(section, {})
            }
            section_summary: dict[str, Any] = {}
            for name in sorted(metric_names):
                values = [
                    float(record[section][name])
                    for record in group
                    if isinstance(record.get(section, {}).get(name), (int, float))
                    and math.isfinite(float(record[section][name]))
                ]
                if not values:
                    continue
                stdev = statistics.stdev(values) if len(values) > 1 else 0.0
                section_summary[name] = {
                    "n": len(values),
                    "mean": statistics.fmean(values),
                    "stdev": stdev,
                    "ci95_half_width": 1.96 * stdev / math.sqrt(len(values)),
                }
            treatment_summary[section] = section_summary
        aggregate.setdefault(trace_label, {})[treatment] = treatment_summary
    return aggregate


def _result_path(
    output_dir: Path, trace_label: str, repetition: int, treatment: str
) -> Path:
    return (
        output_dir
        / trace_label
        / f"repeat_{repetition:03d}"
        / f"{treatment}.json"
    )


def _completed_records(
    output_dir: Path,
    traces: list[tuple[str, Path]],
    repetitions: int,
    treatments: list[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for trace_label, trace_path in traces:
        for repetition in range(1, repetitions + 1):
            for treatment in treatments:
                result_path = _result_path(
                    output_dir, trace_label, repetition, treatment
                )
                if not result_is_complete(result_path):
                    continue
                result = json.loads(result_path.read_text(encoding="utf-8"))
                records.append(
                    {
                        "trace_label": trace_label,
                        "trace": str(trace_path.resolve()),
                        "repetition": repetition,
                        "treatment": treatment,
                        "result": str(result_path.resolve()),
                        "summary": result.get("summary", {}),
                        "attribution": result.get("attribution", {}),
                        "z_stability": result.get("z_stability", {}),
                    }
                )
    return records


def _write_manifest(
    output_dir: Path,
    config_path: Path,
    config: dict[str, Any],
    traces: list[tuple[str, Path]],
    repetitions: int,
    treatments: list[str],
) -> None:
    records = _completed_records(
        output_dir, traces, repetitions, treatments
    )
    total_jobs = len(traces) * repetitions * len(treatments)
    manifest = {
        "experiment": "F1_baselines",
        "config": str(config_path.resolve()),
        "execution_fingerprint": _execution_fingerprint(config, treatments),
        "model": config["model"],
        "serial_execution": True,
        "repetitions": repetitions,
        "treatments": treatments,
        "traces": [
            {"label": label, "path": str(path.resolve())}
            for label, path in traces
        ],
        "progress": {
            "completed": len(records),
            "total": total_jobs,
            "remaining": total_jobs - len(records),
        },
        "records": records,
        "aggregate": aggregate_records(records),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    temporary_path = output_dir / "manifest.json.partial"
    temporary_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(manifest_path)


def _check_existing_manifest(output_dir: Path, fingerprint: str) -> None:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    existing = manifest.get("execution_fingerprint")
    if existing is not None and existing != fingerprint:
        raise ValueError(
            "the output directory was created with different execution "
            "parameters; use a new output directory"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--trace",
        action="append",
        type=_trace_spec,
        required=True,
        metavar="[LABEL=]PATH",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--repetitions",
        type=int,
        help="Override experiment.repetitions (use 1 for a resumable screening run).",
    )
    parser.add_argument(
        "--treatment",
        action="append",
        dest="selected_treatments",
        help=(
            "Run only this configured treatment; may be repeated. By default, "
            "uses experiment.treatments."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    experiment = config.get("experiment", {})
    repetitions = (
        args.repetitions
        if args.repetitions is not None
        else int(experiment.get("repetitions", 1))
    )
    treatments = (
        list(args.selected_treatments)
        if args.selected_treatments
        else list(experiment.get("treatments", config["treatments"].keys()))
    )
    if repetitions < 1:
        raise ValueError("experiment.repetitions must be at least one")
    unknown = set(treatments) - set(config["treatments"])
    if unknown:
        raise ValueError(
            f"experiment.treatments contains unknown names: {', '.join(sorted(unknown))}"
        )
    missing = [str(path) for _, path in args.trace if not path.is_file()]
    if missing and not args.dry_run:
        raise FileNotFoundError(f"trace files do not exist: {', '.join(missing)}")

    fingerprint = _execution_fingerprint(config, treatments)
    _check_existing_manifest(args.output_dir, fingerprint)
    if not args.dry_run:
        _write_manifest(
            args.output_dir,
            args.config,
            config,
            args.trace,
            repetitions,
            treatments,
        )

    skipped = 0
    completed = 0
    for trace_label, trace_path in args.trace:
        for repetition in range(1, repetitions + 1):
            for treatment in treatments:
                result_path = _result_path(
                    args.output_dir, trace_label, repetition, treatment
                )
                if result_is_complete(result_path):
                    skipped += 1
                    print(
                        f"[skip] trace={trace_label} repeat={repetition} "
                        f"treatment={treatment}",
                        flush=True,
                    )
                    continue
                print(
                    f"[run] trace={trace_label} repeat={repetition} "
                    f"treatment={treatment}",
                    flush=True,
                )
                run_trace(
                    config,
                    treatment,
                    trace_path,
                    result_path,
                    dry_run=args.dry_run,
                )
                if not args.dry_run:
                    completed += 1
                    _write_manifest(
                        args.output_dir,
                        args.config,
                        config,
                        args.trace,
                        repetitions,
                        treatments,
                    )

    print(
        f"Finished: newly completed={completed}, skipped={skipped}, "
        f"output={args.output_dir}"
    )


if __name__ == "__main__":
    main()
