"""Run serial treatments with frozen provenance and strict resume checks."""
import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

from checks import freeze_json, read_trace, sha, validate_result
from server import load_config, server_command, replay_command, _wait_for_server, _stop_server


PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[2]


def fingerprints():
    sources = sorted((PACKAGE / 'runtime').glob('*.py')) + [REPO / 'vllm/v1/core/sched/scheduler.py']
    return {p.relative_to(REPO).as_posix(): sha(p) for p in sources}


def execute(config_path, traces, methods, output, timeout=1800, dry_run=False):
    config = load_config(config_path)
    parsed = {str(p): read_trace(p) for p in traces}
    commands = {method: server_command(config, method) for method in methods}
    spec = dict(config=config, traces={p.as_posix(): sha(p) for p in traces},
                treatments=methods, source_sha256=fingerprints())
    if (output / 'execution.json').exists():
        old = json.loads((output / 'execution.json').read_text(encoding='utf-8'))
        if old != spec:
            raise ValueError(f'Execution inputs or sources changed: {output}; use a new output directory')
    if not dry_run and not (output / 'execution.json').exists():
        freeze_json(output / 'execution.json', spec)
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(config['server']['cuda_visible_devices'])
    env['HF_HUB_OFFLINE'] = '1'
    host, port = config['server']['host'], int(config['server']['port'])
    for method in methods:
        todo = []
        for trace in traces:
            result = output / method / (trace.stem + '.json')
            if result.exists():
                validate_result(result, parsed[str(trace)])
                print(f'SKIP {method} {trace.stem}', flush=True)
            else:
                todo.append(trace)
        if not todo:
            continue
        folder = output / method
        if dry_run:
            print(json.dumps(dict(method=method, server=commands[method], traces=[str(p) for p in todo])))
            continue
        folder.mkdir(parents=True, exist_ok=True)
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, port))
        print(f'START {method}', flush=True)
        with (folder / 'server.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen(commands[method], stdout=log, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)
            try:
                _wait_for_server(f'http://{host}:{port}/health', process, config['server']['startup_timeout_s'])
                for trace in todo:
                    result = folder / (trace.stem + '.json')
                    partial = result.with_suffix('.json.partial')
                    replay = replay_command(config, trace, partial)
                    replay[1] = str(PACKAGE / 'runtime/replay_observed.py')
                    with result.with_suffix('.replay.log').open('w', encoding='utf-8') as replay_log:
                        subprocess.run(replay, stdout=replay_log, stderr=subprocess.STDOUT,
                                       env=env, timeout=timeout, check=True)
                    validate_result(partial, parsed[str(trace)])
                    partial.replace(result)
                    print(f'DONE {method} {trace.stem}', flush=True)
            finally:
                _stop_server(process)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--trace', type=Path, action='append', required=True)
    parser.add_argument('--treatment', action='append', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--replay-timeout-s', type=float, default=1800)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    execute(args.config, args.trace, args.treatment, args.output_dir,
            args.replay_timeout_s, args.dry_run)
