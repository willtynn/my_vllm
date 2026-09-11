import json
import sys
from pathlib import Path

import yaml

from benchmarks.lyraserve_tail import run_f1_baselines
from benchmarks.lyraserve_tail.experiment_runner import (
    replay_command,
    result_is_complete,
    server_command,
)
from benchmarks.lyraserve_tail.run_f1_baselines import aggregate_records


def _config(repetitions: int = 2) -> dict:
    return {
        "model": "dummy",
        "server": {
            "vllm_bin": ".venv/bin/vllm",
            "host": "127.0.0.1",
            "port": 8000,
            "args": {
                "max_model_len": 4096,
                "enable_chunked_prefill": True,
                "enable_prefix_caching": False,
            },
        },
        "replay": {"token_id": 42, "warmup_requests": 10},
        "experiment": {
            "repetitions": repetitions,
            "treatments": ["fcfs", "ema_utilization"],
        },
        "treatments": {
            "fcfs": {"scheduling_policy": "fcfs"},
            "ema_utilization": {
                "scheduling_policy": "ema_utilization",
                "args": {
                    "baseline_ema_alpha": 0.2,
                    "lyraserve_tail_admission_upper_ratio": 0.83,
                },
            },
        },
    }


def _complete_result(path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "requests": [],
                "summary": {"p99_ttlt_s": 1.0},
                "attribution": {},
                "z_stability": {},
            }
        ),
        encoding="utf-8",
    )


def test_commands_are_built_only_from_configured_parameters(tmp_path) -> None:
    config = _config()
    server = server_command(config, "ema_utilization")
    replay = replay_command(config, tmp_path / "trace.jsonl", tmp_path / "out.json")

    assert server[server.index("--scheduling-policy") + 1] == "ema_utilization"
    assert server[server.index("--baseline-ema-alpha") + 1] == "0.2"
    assert "--enable-chunked-prefill" in server
    assert "--no-enable-prefix-caching" in server
    assert replay[replay.index("--warmup-requests") + 1] == "10"


def test_server_command_can_keep_native_execution_mode() -> None:
    config = _config()
    config["server"]["enforce_eager"] = False

    assert "--enforce-eager" not in server_command(config, "fcfs")


def test_motivation_fixed_admission_uses_configured_constant_guards() -> None:
    config_path = (
        Path(__file__).parents[3]
        / "benchmarks/lyraserve_tail/motivation/configs/experiment.yaml"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for suffix, expected in (("07", "0.7"), ("08", "0.8"), ("09", "0.9")):
        command = server_command(config, f"fixed_admission_{suffix}")

        assert command[command.index("--scheduling-policy") + 1] == "lyraserve_tail"
        assert command[command.index("--lyraserve-tail-variant") + 1] == "no_z"
        assert (
            command[command.index("--lyraserve-tail-admission-upper-ratio") + 1]
            == expected
        )
        assert "--baseline-signal-source" not in command


def test_result_completion_rejects_partial_or_invalid_files(tmp_path) -> None:
    result = tmp_path / "result.json"
    partial = tmp_path / "result.json.partial"
    partial.write_text('{"summary":', encoding="utf-8")

    assert not result_is_complete(result)
    assert not result_is_complete(partial)

    _complete_result(result)
    assert result_is_complete(result)


def test_aggregate_records_computes_confidence_interval() -> None:
    records = [
        {
            "trace_label": "dynamic",
            "treatment": "full",
            "summary": {"p99_ttlt_s": value},
            "attribution": {},
            "z_stability": {},
        }
        for value in (1.0, 3.0)
    ]

    metric = aggregate_records(records)["dynamic"]["full"]["summary"]["p99_ttlt_s"]

    assert metric["n"] == 2
    assert metric["mean"] == 2.0
    assert metric["ci95_half_width"] > 0.0


def test_f1_runs_serially_and_skips_completed_results(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(_config()), encoding="utf-8")
    trace = tmp_path / "trace.jsonl"
    trace.write_text("{}\n", encoding="utf-8")
    output_dir = tmp_path / "results"
    calls = []

    def fake_run_trace(config, treatment, trace_path, result_path, *, dry_run=False):
        calls.append((treatment, result_path))
        _complete_result(result_path)
        return {"server_command": [], "replay_command": []}

    monkeypatch.setattr(run_f1_baselines, "run_trace", fake_run_trace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_f1_baselines.py",
            "--config",
            str(config_path),
            "--trace",
            f"dynamic={trace}",
            "--output-dir",
            str(output_dir),
        ],
    )

    run_f1_baselines.main()

    assert [treatment for treatment, _ in calls] == [
        "fcfs",
        "ema_utilization",
        "fcfs",
        "ema_utilization",
    ]
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["serial_execution"] is True
    assert manifest["progress"] == {"completed": 4, "remaining": 0, "total": 4}

    calls.clear()
    run_f1_baselines.main()
    assert calls == []


def test_f1_can_select_one_treatment(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(_config(repetitions=1)), encoding="utf-8")
    trace = tmp_path / "trace.jsonl"
    trace.write_text("{}\n", encoding="utf-8")
    calls = []

    def fake_run_trace(config, treatment, trace_path, result_path, *, dry_run=False):
        calls.append(treatment)
        _complete_result(result_path)
        return {"server_command": [], "replay_command": []}

    monkeypatch.setattr(run_f1_baselines, "run_trace", fake_run_trace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_f1_baselines.py",
            "--config",
            str(config_path),
            "--treatment",
            "ema_utilization",
            "--trace",
            f"dynamic={trace}",
            "--output-dir",
            str(tmp_path / "results"),
        ],
    )

    run_f1_baselines.main()

    assert calls == ["ema_utilization"]
    manifest = json.loads((tmp_path / "results/manifest.json").read_text())
    assert manifest["treatments"] == ["ema_utilization"]


def test_f1_can_override_repetitions_for_resumable_screening(
    tmp_path, monkeypatch
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(_config(repetitions=3)), encoding="utf-8")
    trace = tmp_path / "trace.jsonl"
    trace.write_text("{}\n", encoding="utf-8")
    calls = []

    def fake_run_trace(config, treatment, trace_path, result_path, *, dry_run=False):
        calls.append((treatment, result_path))
        _complete_result(result_path)
        return {"server_command": [], "replay_command": []}

    monkeypatch.setattr(run_f1_baselines, "run_trace", fake_run_trace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_f1_baselines.py",
            "--config",
            str(config_path),
            "--repetitions",
            "1",
            "--trace",
            f"dynamic={trace}",
            "--output-dir",
            str(tmp_path / "results"),
        ],
    )

    run_f1_baselines.main()

    assert len(calls) == 2
    manifest = json.loads((tmp_path / "results/manifest.json").read_text())
    assert manifest["repetitions"] == 1
    assert manifest["progress"] == {"completed": 2, "remaining": 0, "total": 2}
