#!/usr/bin/env python3
"""Run one scheduler treatment on one timed trace with a fresh vLLM server."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    for key in ("model", "server", "replay", "treatments"):
        if key not in config:
            raise ValueError(f"{path} is missing {key!r}")
    if not isinstance(config["treatments"], dict) or not config["treatments"]:
        raise ValueError("config.treatments must be a non-empty mapping")
    return config


def _option_args(options: dict[str, Any]) -> list[str]:
    """Translate YAML option names into command-line arguments."""
    result: list[str] = []
    for name, value in options.items():
        flag = name if name.startswith("--") else f"--{name.replace('_', '-')}"
        if value is None:
            continue
        if isinstance(value, bool):
            result.append(flag if value else f"--no-{flag.removeprefix('--')}")
        elif isinstance(value, list):
            for item in value:
                result.extend((flag, str(item)))
        else:
            result.extend((flag, str(value)))
    return result


def _treatment_config(config: dict[str, Any], treatment: str) -> dict[str, Any]:
    try:
        selected = config["treatments"][treatment]
    except KeyError as error:
        available = ", ".join(config["treatments"])
        raise ValueError(
            f"unknown treatment {treatment!r}; configured treatments: {available}"
        ) from error
    if not isinstance(selected, dict) or "scheduling_policy" not in selected:
        raise ValueError(
            f"config.treatments.{treatment} needs scheduling_policy"
        )
    return selected


def server_command(config: dict[str, Any], treatment: str) -> list[str]:
    server = config["server"]
    selected = _treatment_config(config, treatment)
    command = [
        str(server.get("vllm_bin", ".venv/bin/vllm")),
        "serve",
        str(config["model"]),
        "--host",
        str(server.get("host", "127.0.0.1")),
        "--port",
        str(server.get("port", 8000)),
        "--scheduling-policy",
        str(selected["scheduling_policy"]),
    ]
    # Preserve the historical F1 runner behavior by default, while allowing
    # experiments that explicitly need the native vLLM execution mode.
    if server.get("enforce_eager", True):
        command.append("--enforce-eager")
    command.extend(_option_args(server.get("args", {})))
    command.extend(_option_args(selected.get("args", {})))
    return command


def replay_command(
    config: dict[str, Any], trace: Path, output: Path
) -> list[str]:
    server = config["server"]
    replay = config["replay"]
    host = str(server.get("host", "127.0.0.1"))
    port = int(server.get("port", 8000))
    command = [
        sys.executable,
        str(SCRIPT_DIR / "replay_trace.py"),
        "--model",
        str(config["model"]),
        "--trace",
        str(trace),
        "--endpoint",
        f"http://{host}:{port}/v1/completions",
        "--metrics-url",
        f"http://{host}:{port}/metrics",
        "--output",
        str(output),
    ]
    command.extend(_option_args(replay))
    return command


def _wait_for_server(
    health_url: str, process: subprocess.Popen[Any], timeout_s: float
) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM server exited with code {process.returncode}")
        try:
            with opener.open(health_url, timeout=2) as response:
                if response.status < 400:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError(f"vLLM server did not become ready within {timeout_s}s")


def _stop_server(process: subprocess.Popen[Any], timeout_s: float = 30.0) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=timeout_s)
        return
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def result_is_complete(path: Path) -> bool:
    """Return true only for a fully written replay result."""
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(payload.get("summary"), dict) and isinstance(
        payload.get("requests"), list
    )


def run_trace(
    config: dict[str, Any],
    treatment: str,
    trace: Path,
    result_path: Path,
    *,
    dry_run: bool = False,
) -> dict[str, list[str]]:
    """Start vLLM, replay one trace, stop vLLM, and atomically publish result."""
    if not trace.is_file() and not dry_run:
        raise FileNotFoundError(trace)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_result = result_path.with_suffix(result_path.suffix + ".partial")
    server_cmd = server_command(config, treatment)
    replay_cmd = replay_command(config, trace, temporary_result)
    if dry_run:
        print(f"server: {shlex.join(server_cmd)}")
        print(f"replay: {shlex.join(replay_cmd)}")
        return {"server_command": server_cmd, "replay_command": replay_cmd}

    server = config["server"]
    environment = os.environ.copy()
    visible_devices = server.get("cuda_visible_devices")
    if visible_devices is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(visible_devices)
    host = str(server.get("host", "127.0.0.1"))
    port = int(server.get("port", 8000))
    startup_timeout_s = float(server.get("startup_timeout_s", 600.0))
    server_log_path = result_path.with_suffix(".server.log")
    replay_log_path = result_path.with_suffix(".replay.log")
    temporary_result.unlink(missing_ok=True)

    with server_log_path.open("w", encoding="utf-8") as server_log:
        process = subprocess.Popen(
            server_cmd,
            stdout=server_log,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
        try:
            _wait_for_server(
                f"http://{host}:{port}/health", process, startup_timeout_s
            )
            with replay_log_path.open("w", encoding="utf-8") as replay_log:
                subprocess.run(
                    replay_cmd,
                    check=True,
                    env=environment,
                    stdout=replay_log,
                    stderr=subprocess.STDOUT,
                )
        finally:
            _stop_server(process)

    if not result_is_complete(temporary_result):
        raise RuntimeError(f"replay did not produce a complete result: {temporary_result}")
    temporary_result.replace(result_path)
    return {"server_command": server_cmd, "replay_command": replay_cmd}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--treatment", required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--port",
        type=int,
        help="Override server.port (useful for concurrent isolated runs).",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        help="Override server.cuda_visible_devices for this run.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun even when --output already contains a complete result.",
    )
    args = parser.parse_args()
    config = copy.deepcopy(load_config(args.config))
    if args.port is not None:
        config["server"]["port"] = args.port
    if args.cuda_visible_devices is not None:
        config["server"]["cuda_visible_devices"] = args.cuda_visible_devices
    if result_is_complete(args.output) and not args.force:
        print(f"Skip completed result: {args.output}")
        return
    run_trace(
        config,
        args.treatment,
        args.trace,
        args.output,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
