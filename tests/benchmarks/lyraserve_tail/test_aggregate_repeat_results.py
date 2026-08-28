import csv
import json

import pytest

from benchmarks.lyraserve_tail.aggregate_repeat_results import (
    aggregate_rows,
    find_missing_repeats,
    load_repeat_results,
    write_csv,
)


def _write_result(path, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "summary": {"p99_ttft_s": value, "ignored": None},
                "attribution": {"preemptions": value * 10},
                "z_stability": {},
            }
        ),
        encoding="utf-8",
    )


def test_aggregates_repeat_directories_into_flat_csv(tmp_path) -> None:
    root = tmp_path / "results"
    _write_result(root / "workload" / "repeat_001" / "full.json", 1.0)
    _write_result(root / "workload" / "repeat_002" / "full.json", 3.0)

    records, issues = load_repeat_results(root)
    rows, fieldnames = aggregate_rows(records)
    output = root / "aggregate.csv"
    write_csv(output, rows, fieldnames)

    assert not issues
    with output.open(encoding="utf-8", newline="") as input_file:
        (row,) = csv.DictReader(input_file)
    assert row["group"] == "workload"
    assert row["treatment"] == "full"
    assert row["n"] == "2"
    assert row["repeats"] == "001;002"
    assert float(row["summary_p99_ttft_s_mean"]) == 2.0
    assert float(row["summary_p99_ttft_s_stdev"]) == pytest.approx(2**0.5)
    assert float(row["summary_p99_ttft_s_ci95_halfwidth"]) == pytest.approx(1.96)
    assert float(row["attribution_preemptions_mean"]) == 20.0


def test_reports_invalid_json_and_missing_treatment_repeat(tmp_path) -> None:
    root = tmp_path / "workload"
    _write_result(root / "repeat_001" / "full.json", 1.0)
    _write_result(root / "repeat_002" / "full.json", 2.0)
    _write_result(root / "repeat_001" / "no_z.json", 3.0)
    invalid = root / "repeat_002" / "broken.json"
    invalid.write_text("not json", encoding="utf-8")

    records, issues = load_repeat_results(root)

    assert len(issues) == 1
    assert "broken.json" in issues[0]
    assert find_missing_repeats(records) == ["workload/no_z: missing repeat_002"]
