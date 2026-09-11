import json
from pathlib import Path

import pytest
import yaml

from benchmarks.lyraserve_tail.analyze_length_sweep_results import (
    build_summary_rows,
    static_thresholds,
)
from benchmarks.lyraserve_tail.generate_length_sweep_workloads import (
    generate_length_sweep_workloads,
    load_length_sweep_config,
)


def _write_source(path: Path) -> None:
    records = [
        {
            "at_s": at_s,
            "request_id": f"azure-{index}",
            "prompt_tokens": 10 + index,
            "output_tokens": 5 + index,
        }
        for index, at_s in enumerate((0.0, 0.25, 1.0))
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def _write_config(path: Path, source: Path, output_dir: Path) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "source_trace": str(source),
                "output_dir": str(output_dir),
                "warmup_requests": 1,
                "max_model_len": 128,
                "baseline": {"prompt_tokens": 32, "output_tokens": 8},
                "input_sweep": {"prompt_tokens": [16, 64]},
                "output_sweep": {"output_tokens": [4, 16]},
            }
        ),
        encoding="utf-8",
    )


def test_generates_orthogonal_length_sweeps_with_shared_arrivals(tmp_path) -> None:
    source = tmp_path / "source.jsonl"
    config_path = tmp_path / "config.yaml"
    output_dir = tmp_path / "generated"
    _write_source(source)
    _write_config(config_path, source, output_dir)

    manifest_path = generate_length_sweep_workloads(
        load_length_sweep_config(config_path)
    )
    manifest = json.loads(manifest_path.read_text())

    assert manifest["request_count"] == 3
    assert manifest["measured_requests"] == 2
    assert len(manifest["traces"]) == 5
    for trace in manifest["traces"]:
        records = [json.loads(line) for line in Path(trace["path"]).read_text().splitlines()]
        assert [record["at_s"] for record in records] == [0.0, 0.25, 1.0]
        assert {record["prompt_tokens"] for record in records} == {
            trace["prompt_tokens"]
        }
        assert {record["output_tokens"] for record in records} == {
            trace["output_tokens"]
        }


def test_rejects_variant_longer_than_model_context(tmp_path) -> None:
    source = tmp_path / "source.jsonl"
    config_path = tmp_path / "config.yaml"
    _write_source(source)
    _write_config(config_path, source, tmp_path / "generated")
    config = yaml.safe_load(config_path.read_text())
    config["output_sweep"]["output_tokens"] = [100]
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="exceeds max_model_len"):
        load_length_sweep_config(config_path)


def _metric(mean: float) -> dict:
    return {"mean": mean, "ci95_half_width": 0.1, "n": 3}


def test_analysis_selects_best_threshold_per_length() -> None:
    runner_config = {
        "treatments": {
            "low": {
                "scheduling_policy": "static_threshold",
                "args": {"lyraserve_tail_admission_upper_ratio": 0.8},
            },
            "high": {
                "scheduling_policy": "static_threshold",
                "args": {"lyraserve_tail_admission_upper_ratio": 0.9},
            },
            "fcfs": {"scheduling_policy": "fcfs"},
        }
    }
    workload_manifest = {
        "traces": [
            {
                "label": "input_short",
                "sweep": "input",
                "prompt_tokens": 16,
                "output_tokens": 8,
            },
            {
                "label": "baseline",
                "sweep": "baseline",
                "prompt_tokens": 32,
                "output_tokens": 8,
            },
        ]
    }
    result_manifest = {
        "aggregate": {
            "input_short": {
                "low": {"summary": {"output_throughput_tokens_per_s": _metric(9)}},
                "high": {"summary": {"output_throughput_tokens_per_s": _metric(10)}},
            },
            "baseline": {
                "low": {"summary": {"output_throughput_tokens_per_s": _metric(8)}},
                "high": {"summary": {"output_throughput_tokens_per_s": _metric(7)}},
            },
        }
    }

    rows = build_summary_rows(
        result_manifest,
        workload_manifest,
        runner_config,
        "output_throughput",
    )
    best = {(row["sweep"], row["trace_label"]): row for row in rows if row["is_best"]}

    assert static_thresholds(runner_config) == {"low": 0.8, "high": 0.9}
    assert best[("input", "input_short")]["threshold"] == 0.9
    assert best[("input", "baseline")]["threshold"] == 0.8
    assert best[("output", "baseline")]["threshold"] == 0.8
