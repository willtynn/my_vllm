import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from benchmarks.lyraserve_tail.convert_azure_llm_trace import (
    AzureRequest,
    convert_window,
    load_azure_csv,
)
from benchmarks.lyraserve_tail.generate_azure_workload import load_workload_config


def _rows() -> list[AzureRequest]:
    start = datetime.fromisoformat("2023-11-16 18:15:00")
    return [
        AzureRequest(10, start, 100, 20),
        AzureRequest(11, start + timedelta(seconds=1), 5000, 100),
        AzureRequest(12, start + timedelta(seconds=4), 300, 80),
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
        "azure-conversation-000010",
        "azure-conversation-000011",
        "azure-conversation-000012",
    ]
    assert not output.with_suffix(".manifest.json").exists()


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
        "window_start: 0\nrequest_count: 2\narrival_scale: 1\nload_factor: 0.9\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown: load_factor"):
        load_workload_config(config_path)


def test_load_azure_csv_rejects_out_of_order_timestamp(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    with source.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["TIMESTAMP", "ContextTokens", "GeneratedTokens"])
        writer.writerow(["2023-11-16 18:15:01.0", 10, 20])
        writer.writerow(["2023-11-16 18:15:00.0", 10, 20])

    with pytest.raises(ValueError, match="not ordered"):
        load_azure_csv(source)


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
