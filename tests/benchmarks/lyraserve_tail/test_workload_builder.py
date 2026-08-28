import pytest

from benchmarks.lyraserve_tail.workload_builder import (
    load_content_pool,
    poisson_arrivals,
    sample_content_stream,
)


def test_poisson_arrivals_scale_with_target_qps() -> None:
    arrivals = poisson_arrivals(10000, qps=5.0, seed=7)

    actual_qps = (len(arrivals) - 1) / arrivals[-1]
    assert actual_qps == pytest.approx(5.0, rel=0.03)


def test_calibration_samples_one_mixed_trace_deterministically(tmp_path) -> None:
    trace = tmp_path / "mixed.jsonl"
    trace.write_text(
        '{"request_id":"short","prompt_tokens":10,"output_tokens":20}\n'
        '{"request_id":"long","prompt_tokens":100,"output_tokens":200}\n',
        encoding="utf-8",
    )
    pool = load_content_pool(trace, max_model_len=4096)

    first = sample_content_stream(pool, n_requests=100, seed=3)
    second = sample_content_stream(pool, n_requests=100, seed=3)

    assert first == second
    assert {item.source_request_id for item in first} == {"short", "long"}
