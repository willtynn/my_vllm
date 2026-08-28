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


def _rows() -> list[AzureRequest]:
    start = datetime.fromisoformat("2023-11-16 18:15:00")
    return [
        AzureRequest(10, start, 100, 20),
        AzureRequest(11, start + timedelta(seconds=1), 5000, 100),
        AzureRequest(12, start + timedelta(seconds=4), 300, 80),
    ]


def test_convert_window_preserves_joint_trace_and_uniformly_scales(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    source.write_text("placeholder", encoding="utf-8")
    output = tmp_path / "trace.jsonl"

    manifest = convert_window(
        _rows(),
        output,
        dataset="conversation",
        source_path=source,
        start_index=0,
        requests=3,
        warmup_requests=1,
        max_model_len=4096,
        target_output_tokens_per_s=100.0,
    )

    records = [json.loads(line) for line in output.read_text().splitlines()]
    # 200 recorded output tokens over the scaled horizon at 100 token/s.
    assert [record["at_s"] for record in records] == [0.0, 0.5, 2.0]
    assert [record["output_tokens"] for record in records] == [20, 100, 80]
    assert records[1]["prompt_tokens"] == 3996
    assert records[1]["source_prompt_tokens"] == 5000
    assert [record["warmup"] for record in records] == [True, False, False]
    assert manifest["prompts_clamped_for_model_len"] == 1
    assert manifest["time_transform"]["target_output_tokens_per_s"] == 100.0


def test_load_azure_csv_rejects_out_of_order_timestamp(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    with source.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["TIMESTAMP", "ContextTokens", "GeneratedTokens"])
        writer.writerow(["2023-11-16 18:15:01.0", 10, 20])
        writer.writerow(["2023-11-16 18:15:00.0", 10, 20])

    with pytest.raises(ValueError, match="not ordered"):
        load_azure_csv(source)


def test_convert_window_rejects_output_longer_than_model(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("placeholder", encoding="utf-8")
    rows = _rows()
    rows[1] = AzureRequest(rows[1].source_index, rows[1].timestamp, 10, 4096)

    with pytest.raises(ValueError, match="incompatible"):
        convert_window(
            rows,
            tmp_path / "trace.jsonl",
            dataset="conversation",
            source_path=source,
            start_index=0,
            requests=3,
            warmup_requests=0,
            max_model_len=4096,
            target_output_tokens_per_s=100.0,
        )
