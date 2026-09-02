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


def test_load_rows_uses_common_measurement_window(tmp_path) -> None:
    result_path = tmp_path / "raw.json"
    result_path.write_text(
        json.dumps(
            {
                "measurement_start_s": 0.0,
                "z_timeseries": [
                    {
                        "elapsed_s": 0.0,
                        "useful_progress_tokens": 200.0,
                        "recomputed_tokens": 100.0,
                    },
                    {
                        "elapsed_s": 1200.0,
                        "useful_progress_tokens": 1000.0,
                        "recomputed_tokens": 500.0,
                    },
                ],
                "requests": [
                    {
                        "at_s": 1.0,
                        "warmup": False,
                        "status": 200,
                        "ttft_s": 1.0,
                        "latency_s": 2.0,
                        "output_tokens": 10,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    result_dir = tmp_path / "results_scale48"
    _write_manifest(result_dir, "default_fcfs")
    manifest_path = result_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["records"][0]["result"] = str(result_path)
    manifest["records"][0]["attribution"] = {
        "capacity_preemptions": 1,
        "useful_progress_tokens": 800,
        "recomputed_tokens": 400,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    row = load_rows(tmp_path, measurement_window_s=1200)[0]

    assert row["goodput_tps"] == 800 / 1200
    assert row["waste_throughput_tps"] == 400 / 1200
    assert row["raw_compute_throughput_tps"] == 1.0
