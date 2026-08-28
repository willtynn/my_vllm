#!/usr/bin/env python3
"""Calibrate one configured GPU/model serially with resumable FCFS runs."""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

try:
    from .experiment_runner import load_config, result_is_complete, run_trace
    from .workload_builder import (
        canonical_profile_id,
        load_content_pool,
        poisson_arrivals,
        sample_content_stream,
        stable_seed,
        statistics_mean,
        write_trace,
    )
except ImportError:
    from experiment_runner import load_config, result_is_complete, run_trace
    from workload_builder import (
        canonical_profile_id,
        load_content_pool,
        poisson_arrivals,
        sample_content_stream,
        stable_seed,
        statistics_mean,
        write_trace,
    )


def _qps_label(qps: float) -> str:
    return f"qps_{qps:g}".replace(".", "p").replace("+", "")


def _hardware_info(config: dict[str, Any]) -> dict[str, Any]:
    server = config["server"]
    tensor_parallel_size = int(
        server.get("args", {}).get("tensor_parallel_size", 1)
    )
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,uuid",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        gpus = []
        for line in result.stdout.splitlines():
            index, name, memory_mb, uuid = [part.strip() for part in line.split(",", 3)]
            gpus.append(
                {
                    "index": int(index),
                    "name": name,
                    "memory_mb": int(memory_mb),
                    "uuid": uuid,
                }
            )
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        gpus = []

    visible = server.get("cuda_visible_devices")
    selected = gpus[:tensor_parallel_size]
    if visible is not None:
        device_ids = [value.strip() for value in str(visible).split(",")]
        selected = [
            gpu
            for device_id in device_ids[:tensor_parallel_size]
            for gpu in gpus
            if str(gpu["index"]) == device_id or gpu["uuid"] == device_id
        ]
    return {
        "cuda_visible_devices": visible if visible is not None else "inherited",
        "gpus": selected,
    }


def _engine_profile(config: dict[str, Any]) -> dict[str, Any]:
    args = dict(config["server"].get("args", {}))
    if "num_gpu_blocks_override" in args:
        args["num_gpu_blocks"] = args.pop("num_gpu_blocks_override")
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--calibration-trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--capacity-profile-output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if "fcfs" not in config["treatments"]:
        raise ValueError("capacity calibration requires treatments.fcfs")
    calibration = config.get("calibration", {})
    qps_values = [float(value) for value in calibration.get("qps", [1, 2, 4, 8])]
    requests = int(calibration.get("requests", 1000))
    warmup_requests = int(calibration.get("warmup_requests", 100))
    repetitions = int(calibration.get("repetitions", 1))
    seed = int(calibration.get("seed", 0))
    if any(qps <= 0.0 for qps in qps_values):
        raise ValueError("calibration.qps values must be positive")
    if not 0 <= warmup_requests < requests:
        raise ValueError("calibration.warmup_requests must be in [0, requests)")
    if repetitions < 1:
        raise ValueError("calibration.repetitions must be at least one")

    max_model_len = int(config["server"].get("args", {}).get("max_model_len", 4096))
    content_pool = load_content_pool(args.calibration_trace, max_model_len)
    content = sample_content_stream(
        content_pool,
        requests,
        stable_seed(seed, "calibration-content"),
    )
    mean_output_tokens = statistics_mean(
        [float(record.output_tokens) for record in content]
    )
    calibration_config = copy.deepcopy(config)
    calibration_config["replay"]["warmup_requests"] = warmup_requests

    qps_by_label: dict[str, float] = {}
    trace_paths: dict[str, Path] = {}
    trace_dir = args.output_dir / "calibration_traces"
    for qps in sorted(set(qps_values)):
        label = _qps_label(qps)
        qps_by_label[label] = qps
        trace_path = trace_dir / f"{label}.jsonl"
        arrivals = poisson_arrivals(
            len(content), qps, stable_seed(seed, "calibration-arrivals")
        )
        write_trace(trace_path, label, content, arrivals, warmup_requests)
        trace_paths[label] = trace_path

    for label, trace_path in trace_paths.items():
        for repetition in range(1, repetitions + 1):
            result_path = (
                args.output_dir
                / "runs"
                / label
                / f"repeat_{repetition:03d}"
                / "fcfs.json"
            )
            if result_is_complete(result_path):
                print(f"[skip] calibration {label} repeat={repetition}")
                continue
            print(f"[run] calibration {label} repeat={repetition}")
            run_trace(
                calibration_config,
                "fcfs",
                trace_path,
                result_path,
                dry_run=args.dry_run,
            )

    if args.dry_run:
        print("Dry run: capacity profile requires completed results.")
        return

    points = []
    for label, qps in qps_by_label.items():
        throughputs = []
        request_throughputs = []
        for repetition in range(1, repetitions + 1):
            result_path = (
                args.output_dir
                / "runs"
                / label
                / f"repeat_{repetition:03d}"
                / "fcfs.json"
            )
            if not result_is_complete(result_path):
                raise RuntimeError(f"incomplete calibration result: {result_path}")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            throughputs.append(
                float(result["summary"]["output_throughput_tokens_per_s"])
            )
            request_throughputs.append(
                float(result["summary"]["request_throughput_rps"])
            )
        points.append(
            {
                "offered_qps": qps,
                "offered_output_tokens_per_s": qps * mean_output_tokens,
                "achieved_output_tokens_per_s": statistics.fmean(throughputs),
                "achieved_request_throughput_rps": statistics.fmean(
                    request_throughputs
                ),
                "repetitions": repetitions,
            }
        )

    points.sort(key=lambda point: point["offered_qps"])
    mu_tok = max(point["achieved_output_tokens_per_s"] for point in points)
    knee_qps = next(
        point["offered_qps"]
        for point in points
        if point["achieved_output_tokens_per_s"] >= 0.9 * mu_tok
    )
    warnings = []
    if points[-1]["offered_output_tokens_per_s"] < 1.1 * mu_tok:
        warnings.append(
            "highest offered load may not overload the engine; extend calibration.qps"
        )
    payload: dict[str, Any] = {
        "schema_version": 2,
        "model": {"name": config["model"]},
        "hardware": _hardware_info(config),
        "engine": _engine_profile(config),
        "capacity": {
            "saturation_output_tokens_per_s": mu_tok,
            "representative_mean_output_tokens": mean_output_tokens,
            "estimated_saturation_request_rate": mu_tok / mean_output_tokens,
            "knee_offered_qps": knee_qps,
            "points": points,
            "warnings": warnings,
        },
        "calibration": {
            "config": str(args.config.resolve()),
            "source_trace": str(args.calibration_trace.resolve()),
            "source_policy": "sample token lengths from one mixed trace",
            "requests": requests,
            "warmup_discard": warmup_requests,
            "repetitions": repetitions,
            "seed": seed,
        },
    }
    payload["profile_id"] = canonical_profile_id(payload)
    profile_path = (
        args.capacity_profile_output or args.output_dir / "capacity_profile.json"
    )
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = profile_path.with_suffix(profile_path.suffix + ".partial")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_path.replace(profile_path)
    print(json.dumps(payload["capacity"], indent=2, sort_keys=True))
    print(f"Wrote {profile_path}")


if __name__ == "__main__":
    main()
