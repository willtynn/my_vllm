import csv
import json
from pathlib import Path

import pytest

from benchmarks.lyraserve_tail.convert_burstgpt_trace import (
    BurstGPTRequest,
    convert_window,
    load_burstgpt_csv,
)
from benchmarks.lyraserve_tail.generate_burstgpt_workload import (
    load_workload_config,
)


def _rows() -> list[BurstGPTRequest]:
    return [
        BurstGPTRequest(10, 100.0, 100, 20),
        BurstGPTRequest(12, 101.0, 5000, 100),
        BurstGPTRequest(13, 104.0, 300, 80),
    ]


def test_convert_window_preserves_requests_and_uniformly_scales_arrivals(
    tmp_path: Path,
) -> None:
    output = tmp_path / "trace.jsonl"
    convert_window(
        _rows(),
        output,
        window_start=0,
        request_count=3,
        arrival_scale=2.0,
    )

    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["at_s"] for record in records] == [0.0, 0.5, 2.0]
    assert [record["prompt_tokens"] for record in records] == [100, 5000, 300]
    assert [record["output_tokens"] for record in records] == [20, 100, 80]
    assert [record["request_id"] for record in records] == [
        "burstgpt-gpt4-0000010",
        "burstgpt-gpt4-0000012",
        "burstgpt-gpt4-0000013",
    ]
    assert not output.with_suffix(".manifest.json").exists()


def test_load_burstgpt_csv_filters_to_successful_gpt4_in_source_order(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    with source.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "Timestamp",
                "Model",
                "Request tokens",
                "Response tokens",
                "Total tokens",
                "Log Type",
            ]
        )
        writer.writerow([10.0, "ChatGPT", 10, 5, 15, "API log"])
        writer.writerow([11.0, "GPT-4", 100, 20, 120, "Conversation log"])
        writer.writerow([12.0, "GPT-4", 200, 0, 200, "API log"])
        writer.writerow([14.0, "GPT-4", 300, 80, 380, "API log"])

    rows = load_burstgpt_csv(source)
    assert rows == [
        BurstGPTRequest(1, 11.0, 100, 20),
        BurstGPTRequest(3, 14.0, 300, 80),
    ]


def test_load_workload_config_accepts_exactly_three_parameters(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "workload.yaml"
    config_path.write_text(
        "window_start: 5700\nrequest_count: 1200\narrival_scale: 0.5\n",
        encoding="utf-8",
    )
    config = load_workload_config(config_path)
    assert config.window_start == 5700
    assert config.request_count == 1200
    assert config.arrival_scale == 0.5


def test_load_workload_config_rejects_extra_parameters(tmp_path: Path) -> None:
    config_path = tmp_path / "workload.yaml"
    config_path.write_text(
        "window_start: 0\nrequest_count: 2\narrival_scale: 1\nmodel: GPT-4\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown: model"):
        load_workload_config(config_path)


def test_load_burstgpt_csv_rejects_out_of_order_timestamp(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    with source.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            ["Timestamp", "Model", "Request tokens", "Response tokens"]
        )
        writer.writerow([11.0, "GPT-4", 10, 20])
        writer.writerow([10.0, "GPT-4", 10, 20])

    with pytest.raises(ValueError, match="not ordered"):
        load_burstgpt_csv(source)


@pytest.mark.parametrize("arrival_scale", [0.0, -1.0, float("inf")])
def test_convert_window_rejects_invalid_scale(
    tmp_path: Path, arrival_scale: float
) -> None:
    with pytest.raises(ValueError, match="arrival_scale"):
        convert_window(
            _rows(),
            tmp_path / "trace.jsonl",
            window_start=0,
            request_count=3,
            arrival_scale=arrival_scale,
        )
