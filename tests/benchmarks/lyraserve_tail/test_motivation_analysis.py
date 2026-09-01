import json

from benchmarks.lyraserve_tail.motivation.analyze_burstgpt_results import load_rows


def _write_manifest(path, treatment: str) -> None:
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "records": [
                    {
                        "treatment": treatment,
                        "summary": {
                            "successful": 10,
                            "makespan_s": 10.0,
                            "output_throughput_tokens_per_s": 5.0,
                            "p95_ttft_s": 1.0,
                            "p95_latency_s": 2.0,
                        },
                        "attribution": {
                            "capacity_preemptions": 2,
                            "useful_progress_tokens": 1000,
                            "recomputed_tokens": 250,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_load_rows_compares_fcfs_and_fixed_admission(tmp_path) -> None:
    _write_manifest(tmp_path / "results_scale48", "default_fcfs")
    _write_manifest(
        tmp_path / "results_fixed08_scale48", "fixed_admission_08"
    )

    rows = load_rows(tmp_path)

    assert [row["treatment"] for row in rows] == [
        "default_fcfs",
        "fixed_admission_08",
    ]
    assert rows[0]["raw_compute_throughput_tps"] == 125.0
    assert rows[0]["goodput_tps"] == 100.0
    assert rows[0]["goodput_fraction"] == 0.8
