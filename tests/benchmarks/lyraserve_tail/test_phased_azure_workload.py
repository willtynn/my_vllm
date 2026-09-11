import json
from datetime import datetime, timedelta
from pathlib import Path

from benchmarks.lyraserve_tail.convert_azure_llm_trace import AzureRequest
from benchmarks.lyraserve_tail.generate_phased_azure_workload import Segment, generate


def test_generate_preserves_requests_and_scales_each_segment(
    tmp_path: Path, monkeypatch
) -> None:
    rows = [
        AzureRequest(i, datetime(2026, 1, 1) + timedelta(seconds=i), 10 + i, 20 + i)
        for i in range(5)
    ]
    monkeypatch.setattr(
        "benchmarks.lyraserve_tail.generate_phased_azure_workload.load_azure_csv",
        lambda _: rows,
    )
    source = tmp_path / "source.csv"
    source.write_text("test", encoding="utf-8")
    output = tmp_path / "trace.jsonl"
    manifest = generate(
        source,
        output,
        window_start=0,
        segments=[
            Segment("warmup", 1, 1.0, warmup=True, settle_gap_s=3.0),
            Segment("steady", 2, 2.0),
            Segment("stress", 2, 0.5),
        ],
    )
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["at_s"] for record in records] == [0.0, 3.5, 4.0, 6.0, 8.0]
    assert [record["prompt_tokens"] for record in records] == [10, 11, 12, 13, 14]
    assert records[0]["warmup"] is True
    assert all(not record["warmup"] for record in records[1:])
    assert [segment["name"] for segment in manifest["segments"]] == [
        "warmup",
        "steady",
        "stress",
    ]
