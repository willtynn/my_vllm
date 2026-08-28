#!/usr/bin/env python3
"""Aggregate repeated LyraServe-Tail result JSON files into a CSV table."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_SECTIONS = ("summary", "attribution", "z_stability")
REPEAT_PATTERN = re.compile(r"repeat_(\d+)")

MetricName = tuple[str, str]
GroupKey = tuple[str, str]


def _numeric_metrics(
    payload: dict[str, Any], sections: tuple[str, ...]
) -> dict[MetricName, float]:
    metrics: dict[MetricName, float] = {}
    for section in sections:
        values = payload.get(section)
        if not isinstance(values, dict):
            continue
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            numeric_value = float(value)
            if math.isfinite(numeric_value):
                metrics[(section, name)] = numeric_value
    return metrics


def load_repeat_results(
    input_dir: Path,
    sections: tuple[str, ...] = DEFAULT_SECTIONS,
) -> tuple[
    dict[GroupKey, list[tuple[int, dict[MetricName, float]]]],
    list[str],
]:
    """Load direct child JSON files from all repeat_N directories."""
    records: dict[GroupKey, list[tuple[int, dict[MetricName, float]]]] = defaultdict(
        list
    )
    issues: list[str] = []

    repeat_dirs = sorted(
        path
        for path in input_dir.rglob("repeat_*")
        if path.is_dir() and REPEAT_PATTERN.fullmatch(path.name)
    )
    if not repeat_dirs:
        issues.append(f"no repeat_N directories found below {input_dir}")
        return records, issues

    for repeat_dir in repeat_dirs:
        match = REPEAT_PATTERN.fullmatch(repeat_dir.name)
        assert match is not None
        repeat = int(match.group(1))
        relative_group = repeat_dir.parent.relative_to(input_dir)
        group = (
            input_dir.name if relative_group == Path(".") else relative_group.as_posix()
        )
        for result_path in sorted(repeat_dir.glob("*.json")):
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                issues.append(f"skipping {result_path}: {error}")
                continue
            if not isinstance(payload, dict):
                issues.append(
                    f"skipping {result_path}: top-level JSON is not an object"
                )
                continue
            metrics = _numeric_metrics(payload, sections)
            if not metrics:
                issues.append(
                    f"skipping {result_path}: no finite numeric metrics in "
                    f"{', '.join(sections)}"
                )
                continue
            records[(group, result_path.stem)].append((repeat, metrics))
    return records, issues


def aggregate_rows(
    records: dict[GroupKey, list[tuple[int, dict[MetricName, float]]]],
) -> tuple[list[dict[str, str | int | float]], list[str]]:
    """Compute mean, sample stdev, and normal 95% CI half-width."""
    metric_names = sorted(
        {
            metric
            for treatment_records in records.values()
            for _, metrics in treatment_records
            for metric in metrics
        }
    )
    fieldnames = ["group", "treatment", "n", "repeats"]
    for section, metric in metric_names:
        prefix = f"{section}_{metric}"
        fieldnames.extend(
            (
                f"{prefix}_n",
                f"{prefix}_mean",
                f"{prefix}_stdev",
                f"{prefix}_ci95_halfwidth",
            )
        )

    rows: list[dict[str, str | int | float]] = []
    for (group, treatment), treatment_records in sorted(records.items()):
        treatment_records.sort(key=lambda item: item[0])
        row: dict[str, str | int | float] = {
            "group": group,
            "treatment": treatment,
            "n": len(treatment_records),
            "repeats": ";".join(f"{repeat:03d}" for repeat, _ in treatment_records),
        }
        for section, metric in metric_names:
            values = [
                metrics[(section, metric)]
                for _, metrics in treatment_records
                if (section, metric) in metrics
            ]
            if not values:
                continue
            stdev = statistics.stdev(values) if len(values) > 1 else 0.0
            prefix = f"{section}_{metric}"
            row[f"{prefix}_n"] = len(values)
            row[f"{prefix}_mean"] = statistics.fmean(values)
            row[f"{prefix}_stdev"] = stdev
            row[f"{prefix}_ci95_halfwidth"] = 1.96 * stdev / math.sqrt(len(values))
        rows.append(row)
    return rows, fieldnames


def find_missing_repeats(
    records: dict[GroupKey, list[tuple[int, dict[MetricName, float]]]],
) -> list[str]:
    """Report treatment cells missing relative to repeats found in a group."""
    group_repeats: dict[str, set[int]] = defaultdict(set)
    for (group, _), treatment_records in records.items():
        group_repeats[group].update(repeat for repeat, _ in treatment_records)

    missing_messages: list[str] = []
    for (group, treatment), treatment_records in sorted(records.items()):
        present = {repeat for repeat, _ in treatment_records}
        missing = sorted(group_repeats[group] - present)
        if missing:
            labels = ", ".join(f"repeat_{repeat:03d}" for repeat in missing)
            missing_messages.append(f"{group}/{treatment}: missing {labels}")
    return missing_messages


def write_csv(
    output_path: Path,
    rows: list[dict[str, str | int | float]],
    fieldnames: list[str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing repeat_001, repeat_002, ... subdirectories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path (default: INPUT_DIR/aggregate.csv).",
    )
    parser.add_argument(
        "--sections",
        nargs="+",
        default=list(DEFAULT_SECTIONS),
        help="Top-level JSON metric sections to aggregate.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit unsuccessfully when invalid files or missing repeats are found.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        parser.error(f"input directory does not exist: {input_dir}")
    output_path = args.output.resolve() if args.output else input_dir / "aggregate.csv"

    records, issues = load_repeat_results(input_dir, tuple(args.sections))
    if not records:
        for issue in issues:
            print(f"warning: {issue}", file=sys.stderr)
        parser.error(f"no valid result JSON files found below {input_dir}")

    missing = find_missing_repeats(records)
    rows, fieldnames = aggregate_rows(records)
    write_csv(output_path, rows, fieldnames)

    for issue in issues:
        print(f"warning: {issue}", file=sys.stderr)
    for message in missing:
        print(f"warning: {message}", file=sys.stderr)
    print(
        f"Wrote {output_path} ({len(rows)} groups from "
        f"{sum(len(group) for group in records.values())} result files)"
    )
    if args.strict and (issues or missing):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
