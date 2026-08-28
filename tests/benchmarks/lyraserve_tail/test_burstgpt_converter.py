import io
import json

import pytest

from benchmarks.lyraserve_tail.convert_burstgpt_trace import convert_rows


def test_convert_rows_preserves_contiguous_timing_and_filters() -> None:
    rows = [
        {
            "Timestamp": "100.0",
            "Model": "GPT-4",
            "Request tokens": "100",
            "Response tokens": "20",
            "Total tokens": "120",
            "Log Type": "API log",
        },
        {
            "Timestamp": "102.0",
            "Model": "GPT-4",
            "Request tokens": "120",
            "Response tokens": "0",
            "Total tokens": "120",
            "Log Type": "API log",
        },
        {
            "Timestamp": "104.0",
            "Model": "ChatGPT",
            "Request tokens": "900",
            "Response tokens": "200",
            "Total tokens": "1100",
            "Log Type": "Conversation log",
        },
        {
            "Timestamp": "106.0",
            "Model": "GPT-4",
            "Request tokens": "200",
            "Response tokens": "40",
            "Total tokens": "240",
            "Log Type": "API log",
        },
    ]
    output = io.StringIO()

    stats = convert_rows(
        rows,
        output,
        start_timestamp=100.0,
        duration_s=8.0,
        arrival_scale=2.0,
        max_model_len=1024,
    )

    records = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [record["at_s"] for record in records] == [0.0, 3.0]
    assert set(records[0]) == {
        "at_s",
        "request_id",
        "prompt_tokens",
        "output_tokens",
    }
    assert records[1]["prompt_tokens"] == 200
    assert stats.rows_written == 2
    assert stats.failures_dropped == 1
    assert stats.oversized_dropped == 1


def test_convert_rows_rejects_invalid_arrival_scale() -> None:
    with pytest.raises(ValueError, match="arrival_scale"):
        convert_rows([], io.StringIO(), arrival_scale=0.0)


def test_convert_rows_scales_mean_load_to_capacity_target() -> None:
    rows = [
        {
            "Timestamp": str(timestamp),
            "Model": "mixed",
            "Request tokens": str(prompt),
            "Response tokens": str(output),
            "Log Type": "API log",
        }
        for timestamp, prompt, output in (
            (100.0, 10, 20),
            (102.0, 100, 80),
            (104.0, 20, 100),
        )
    ]
    output = io.StringIO()

    stats = convert_rows(rows, output, target_output_tokens_per_s=100.0)
    records = [json.loads(line) for line in output.getvalue().splitlines()]

    assert stats.original_output_tokens_per_s == pytest.approx(50.0)
    assert stats.arrival_scale == pytest.approx(2.0)
    assert records[-1]["at_s"] == pytest.approx(2.0)
