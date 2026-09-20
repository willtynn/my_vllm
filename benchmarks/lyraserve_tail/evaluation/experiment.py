"""Prepare, select, run and audit the Azure/capacity/alternating experiment suite."""
import argparse
import contextlib
import datetime
import json
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from common import (PACKAGE, REPO, RUNTIME, DEFAULT_CONFIG, require, load_json,
                    freeze_json, sha, sources, read_trace, validate_result,
                    server_command, replay_command, _wait_for_server, _stop_server)
from workloads import prepare, select_windows, build_mixed


def manifest_for(output):
    return load_json(output / ('manifest.json' if (output/'manifest.json').exists() else 'prepared.json'))


def check_frozen(output, current_sources=False):
    manifest = manifest_for(output)
    config = yaml.safe_load((output/'input_config.yaml').read_text(encoding='utf-8'))
    require(config == manifest['configuration'], 'Frozen configuration changed')
    runtime = yaml.safe_load((output/'runtime_config.yaml').read_text(encoding='utf-8'))
    require(runtime == {k: config[k] for k in ('schema_version','model','server','replay','treatments')},
            'Runtime configuration changed')
    require(sha(output/'inputs/azure_source.csv') == manifest['source_csv_sha256'], 'Azure CSV changed')
    require(sha(output/'candidates.json') == manifest['candidate_sha256'], 'Workload candidates changed')
    for meta in manifest['traces'].values():
        require(sha(meta['path']) == meta['sha256'], 'Frozen trace changed: '+meta['path'])
    if 'selection_sha256' in manifest:
        require(sha(output/'selection.json') == manifest['selection_sha256'], 'Selection changed')
        selection = load_json(output/'selection.json')
        require(sha(selection['evidence_path']) == selection['evidence_sha256'], 'FCFS selection evidence changed')
        require(sha(output/'candidates.json') == selection['candidate_sha256'], 'Selection candidates changed')
    if current_sources:
        require(sources() == load_json(output/'source_sha256.json'),
                'Experiment or scheduler sources changed; use a new output directory')
    return manifest


def jobs(manifest):
    config = manifest['configuration']['experiment']
    result = []
    for repeat in range(1, config['repetitions']+1):
        rng = random.Random(config['order_seed'] + repeat)
        profiles = list(manifest['traces'])
        if repeat > 1:
            rng.shuffle(profiles)
        for profile in profiles:
            methods = list(config['methods'])
            if repeat > 1:
                rng.shuffle(methods)
            for method in methods:
                result.append(dict(profile=profile, group=manifest['traces'][profile]['group'],
                                   repeat=repeat, method=method))
    return result


def select_jobs(manifest, group='all', methods=None, repeat=None):
    if methods:
        require(set(methods) <= set(manifest['configuration']['experiment']['methods']), 'Unknown method filter')
    if repeat is not None:
        require(1 <= repeat <= manifest['configuration']['experiment']['repetitions'], 'Repeat outside plan')
    selected = [j for j in jobs(manifest) if (group=='all' or j['group']==group)
                and (not methods or j['method'] in methods) and (repeat is None or j['repeat']==repeat)]
    require(selected, 'No jobs selected (mixed requires a frozen selection first)')
    return selected


def job_folder(output, job):
    return output/'runs'/job['profile']/f'repeat_{job["repeat"]:02d}'/job['method']


def execution_spec(output, manifest, job):
    meta = manifest['traces'][job['profile']]
    return dict(job=job, config=load_json(output/'prepared.json')['configuration'],
                trace=meta['path'], trace_sha256=meta['sha256'],
                source_sha256=load_json(output/'source_sha256.json'))


def checked_result(output, manifest, job, current_sources=False):
    folder = job_folder(output, job)
    require((folder/'execution.json').is_file(), f'Missing execution record: {folder}')
    require(load_json(folder/'execution.json') == execution_spec(output, manifest, job),
            f'Execution provenance differs: {folder}')
    if current_sources:
        require(sources() == load_json(output/'source_sha256.json'), 'Current sources differ')
    trace = read_trace(manifest['traces'][job['profile']]['path'])
    require((folder/'result.json').is_file(), f'Missing planned result: {folder}')
    data = validate_result(folder/'result.json', trace)
    if job['method'] == 'fcfs':
        require(data['attribution']['pressure_admission_deferrals'] == 0, 'FCFS unexpectedly deferred admission')
    return data


@contextlib.contextmanager
def gpu_lock(config):
    require(sys.platform != 'win32', 'Inference execution requires Linux; prepare/dry-run/analyze work on Windows')
    import fcntl
    devices = re.sub(r'[^a-zA-Z0-9_-]', '_', str(config['server']['cuda_visible_devices']))
    # Share the lock with the existing motivation runner.
    path = Path(tempfile.gettempdir())/f'my_vllm_motivation_gpu_{devices}.lock'
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another experiment holds {path}') from error
        yield


def execute_job(output, manifest, job, dry_run=False):
    require(sources() == load_json(output/'source_sha256.json'), 'Sources changed during the experiment')
    folder = job_folder(output, job)
    spec = execution_spec(output, manifest, job)
    if (folder/'execution.json').exists():
        require(load_json(folder/'execution.json') == spec, f'Changed execution inputs: {folder}')
    if (folder/'result.json').exists():
        checked_result(output, manifest, job)
        print('SKIP', job, flush=True)
        return
    runtime = yaml.safe_load((output/'runtime_config.yaml').read_text(encoding='utf-8'))
    trace = Path(manifest['traces'][job['profile']]['path'])
    command = server_command(runtime, job['method'])
    replay = replay_command(runtime, trace, folder/'result.json.partial')
    replay[1] = str(RUNTIME/'replay_observed.py')
    if dry_run:
        print(json.dumps(dict(job=job, server=command, replay=replay)), flush=True)
        return
    freeze_json(folder/'execution.json', spec)
    host, port = runtime['server']['host'], int(runtime['server']['port'])
    with socket.socket() as probe:
        probe.bind((host, port))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(runtime['server']['cuda_visible_devices']), HF_HUB_OFFLINE='1')
    print('START', job, flush=True)
    with (folder/'server.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                   cwd=REPO, start_new_session=True)
        try:
            _wait_for_server(f'http://{host}:{port}/health', process, runtime['server']['startup_timeout_s'])
            with (folder/'replay.log').open('w', encoding='utf-8') as replay_log:
                subprocess.run(replay, stdout=replay_log, stderr=subprocess.STDOUT,
                               cwd=REPO, env=env, check=True,
                               timeout=manifest['configuration']['experiment']['replay_timeout_s'])
            validate_result(folder/'result.json.partial', read_trace(trace))
            if job['method'] == 'fcfs':
                require(load_json(folder/'result.json.partial')['attribution']['pressure_admission_deferrals'] == 0,
                        'FCFS unexpectedly deferred admission')
            (folder/'result.json.partial').replace(folder/'result.json')
        finally:
            _stop_server(process)
    print('DONE', job, flush=True)


def run_jobs(output, manifest, selected, dry_run=False):
    check_frozen(output, current_sources=True)
    context = contextlib.nullcontext() if dry_run else gpu_lock(manifest['configuration'])
    with context:
        for job in selected:
            execute_job(output, manifest, job, dry_run)


def calibration_job():
    # This is the normal first Azure FCFS repetition, not an extra GPU run.
    return dict(profile='azure', group='azure', repeat=1, method='fcfs')


def select(output):
    manifest = check_frozen(output, current_sources=True)
    job = calibration_job()
    data = checked_result(output, manifest, job, current_sources=True)
    select_windows(output, data, job_folder(output, job)/'result.json')
    return build_mixed(output)


def audit(output, group='all', methods=None, repeat=None, current_sources=False):
    manifest = check_frozen(output, current_sources)
    require(group not in ('all','mixed') or 'selection_sha256' in manifest,
            'Mixed trace has not been frozen; run calibrate/select first')
    selected = select_jobs(manifest, group, methods, repeat)
    results = []
    for job in selected:
        data = checked_result(output, manifest, job, current_sources)
        path = job_folder(output, job)/'result.json'
        results.append(dict(job=job, path=path.as_posix(), sha256=sha(path), requests=len(data['requests'])))
    full = group=='all' and not methods and repeat is None
    receipt = dict(all_passed=True, full_plan_checked=full, runs=len(results),
                   current_sources_checked=current_sources, results=results,
                   checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    folder = output/'analysis'
    folder.mkdir(exist_ok=True)
    (folder/'audit.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k!='results'}))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','calibrate','select','run','audit','analyze','all'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=Path('benchmark_results/4090/evaluation_v1'))
    parser.add_argument('--group', choices=['all','azure','capacity','mixed'], default='all')
    parser.add_argument('--method', action='append')
    parser.add_argument('--repeat', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--plots', action='store_true')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--check-current-sources', action='store_true')
    args = parser.parse_args()
    os.chdir(REPO)
    output = args.output.resolve()
    if args.action in ('prepare','calibrate','run','all'):
        config = args.config or (output/'input_config.yaml' if (output/'input_config.yaml').exists() else DEFAULT_CONFIG)
        manifest = prepare(config, output)
        if (output/'selection.json').exists():
            manifest = build_mixed(output)
        count = len(manifest['traces'])
        print(f'Prepared {count} traces; mixed selection {"frozen" if count>2 else "pending FCFS evidence"}', flush=True)
    else:
        require(not args.dry_run, '--dry-run applies to prepare/calibrate/run/all')
        manifest = check_frozen(output, args.check_current_sources)
    need_mixed = args.group in ('all','mixed')
    if args.action == 'calibrate' or (args.action=='all' and need_mixed and 'selection_sha256' not in manifest):
        run_jobs(output, manifest, [calibration_job()], args.dry_run)
        if not args.dry_run:
            manifest = select(output)
        else:
            print('Mixed trace will be selected after FCFS finishes; no pressure evidence is fabricated.')
    if args.action == 'select':
        manifest = select(output)
    if args.action in ('run','all'):
        require(not need_mixed or 'selection_sha256' in manifest or args.dry_run,
                'Run calibrate/select first, or use all for the complete pipeline')
        if args.dry_run and args.group=='mixed' and 'selection_sha256' not in manifest:
            print('Mixed-only command preview is pending selection; use calibrate first.')
            return
        selected = select_jobs(manifest, args.group, args.method, args.repeat)
        run_jobs(output, manifest, selected, args.dry_run)
    if args.dry_run:
        return
    if args.action in ('audit','all'):
        audit(output, args.group, args.method, args.repeat, args.check_current_sources or args.action=='all')
    if args.action in ('analyze','all'):
        from report import analyze
        analyze(output, args.group, args.method, args.repeat, args.allow_partial, args.plots)
    if args.action in ('prepare','select','calibrate'):
        print(json.dumps({name:{k:meta[k] for k in ('requests','measured_requests','last_arrival_s')}
                          for name,meta in manifest['traces'].items()}, indent=2))


if __name__ == '__main__':
    main()
