"""Prepare, run, audit and analyze the reusable motivation experiment package."""
import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from runtime.checks import freeze, freeze_json, read_trace, sha, validate_result
from runtime.tracegen import make_trace, method_name

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[2]
DEFAULT_CONFIG = PACKAGE / 'configs/4090.yaml'
DEFAULT_OUTPUT = Path('benchmark_results/4090/motivation_paper_v1')


def valid_count(value, minimum=1):
    assert isinstance(value, int) and not isinstance(value, bool) and value >= minimum, value


def prepare(config_path, output):
    raw = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    plan = raw['motivation']
    azure, synthetic, comparison = plan['azure'], plan['synthetic'], plan['threshold_compare']
    scales, order = azure['scales'], azure['execution_order']
    assert scales and all(math.isfinite(s) and s > 0 for s in scales)
    assert len(scales) == len(set(scales)) == len(order) and set(scales) == set(order)
    assert math.isfinite(azure['source_scale']) and azure['source_scale'] > 0
    thresholds = comparison['thresholds']
    assert thresholds and len(set(thresholds)) == len(thresholds)
    assert all(math.isfinite(t) and 0 < t <= 1 for t in thresholds)
    assert isinstance(comparison['include_fcfs'], bool)
    for value in (plan['load_scan']['repeats'], comparison['repeats'], synthetic['measured_requests']):
        valid_count(value)
    for value in (azure['warmup_requests'], synthetic['warmup_requests']):
        valid_count(value, 0)
    assert math.isfinite(plan['replay_timeout_s']) and plan['replay_timeout_s'] > 0
    assert math.isfinite(raw['replay']['ttft_slo_s']) and raw['replay']['ttft_slo_s'] > 0
    assert raw['replay']['warmup_requests'] == 0, 'Warmup is defined by the trace flags'
    source = PACKAGE / azure['source']
    original = [json.loads(s) for s in source.read_text(encoding='utf-8').splitlines() if s.strip()]
    assert 0 <= azure['warmup_requests'] < len(original)
    assert len({r['request_id'] for r in original}) == len(original)
    profile_names = [p['name'] for p in synthetic['profiles']]
    assert len(set(profile_names)) == len(profile_names)
    assert all(re.fullmatch(r'[a-zA-Z0-9_-]+', p) for p in profile_names)
    azure_names = ['azure_s' + str(float(s)).replace('.', 'p') for s in scales]
    assert not set(profile_names) & set(azure_names)
    assert comparison['profiles'] and len(set(comparison['profiles'])) == len(comparison['profiles'])
    assert set(comparison['profiles']) <= set(profile_names + azure_names)
    freeze(output / 'input_config.yaml', config_path.read_bytes())
    freeze(output / 'inputs/azure_source.jsonl', source.read_bytes())
    runtime = {key: copy.deepcopy(raw[key]) for key in ('schema_version', 'model', 'server', 'replay')}
    parameters = {'fcfs': {'static_threshold': None}}
    runtime['treatments'] = {'fcfs': {'scheduling_policy': 'fcfs'}}
    methods = []
    for threshold in thresholds:
        name = method_name('static', threshold, 2)
        assert name not in runtime['treatments']
        methods.append(name)
        parameters[name] = {'static_threshold': threshold}
        runtime['treatments'][name] = dict(scheduling_policy='static_threshold',
            args=dict(lyraserve_tail_admission_upper_ratio=threshold))
    config = output / 'runtime_config.yaml'
    freeze(config, yaml.safe_dump(runtime, sort_keys=False))
    traces = {}
    for scale, name in zip(scales, azure_names, strict=True):
        rows = [dict(row, at_s=round(row['at_s'] * azure['source_scale'] / scale, 8),
                     warmup=i < azure['warmup_requests'], phase=name) for i, row in enumerate(original)]
        path = output / 'workload' / (name + '.jsonl')
        freeze(path, ''.join(json.dumps(row) + '\n' for row in rows))
        traces[name] = dict(path=path.as_posix(), scale=scale)
    for profile in synthetic['profiles']:
        path = output / 'workload' / (profile['name'] + '_validation.jsonl')
        metadata = make_trace(profile, synthetic['measured_requests'], synthetic['warmup_requests'],
                              synthetic['seed'], path, max_model_len=raw['server']['args']['max_model_len'])
        traces[profile['name']] = dict(metadata, path=path.as_posix())
    for name, meta in traces.items():
        path = Path(meta['path'])
        rows = read_trace(path)
        assert max(r['prompt_tokens'] + r['output_tokens'] for r in rows) <= raw['server']['args']['max_model_len']
        measured = [r for r in rows if not r['warmup']]
        meta.update(sha256=sha(path), requests=len(rows), measured_requests=len(measured),
                    measurement_start_s=measured[0]['at_s'], last_arrival_s=measured[-1]['at_s'])
    jobs = []
    for i in range(plan['load_scan']['repeats']):
        names = ['azure_s' + str(float(s)).replace('.', 'p') for s in order]
        jobs.append(dict(id=f'load_scan/repeat_{i+1:02d}', group='load_scan',
                         repeat=i+1, traces=names if i % 2 == 0 else names[::-1], methods=['fcfs']))
    compare_methods = (['fcfs'] if comparison['include_fcfs'] else []) + methods
    for i in range(comparison['repeats']):
        profiles = comparison['profiles'] if i % 2 == 0 else comparison['profiles'][::-1]
        for profile in profiles:
            jobs.append(dict(id=f'threshold_compare/repeat_{i+1:02d}/{profile}',
                             group='threshold_compare', repeat=i+1, traces=[profile],
                             methods=compare_methods if i % 2 == 0 else compare_methods[::-1]))
    manifest = dict(schema_version=2, configuration=runtime, config=config.as_posix(),
                    input_source_sha256=sha(source), parameters=parameters, traces=traces, jobs=jobs,
                    replay_timeout_s=plan['replay_timeout_s'],
                    planned_runs=sum(len(j['traces']) * len(j['methods']) for j in jobs))
    freeze_json(output / 'manifest.json', manifest)
    return manifest


def load_manifest(output):
    return json.loads((output / 'manifest.json').read_text(encoding='utf-8'))


def selected_jobs(manifest, group='all'):
    return [j for j in manifest['jobs'] if group == 'all' or j['group'] == group]


def planned_results(output, manifest, group='all'):
    for job in selected_jobs(manifest, group):
        for profile in job['traces']:
            meta = manifest['traces'][profile]
            for method in job['methods']:
                result = output / 'runs' / job['id'] / method / (Path(meta['path']).stem + '.json')
                yield job, profile, method, result


def audit(output, group='all', check_current_sources=False):
    manifest = load_manifest(output)
    config = yaml.safe_load(Path(manifest['config']).read_text(encoding='utf-8'))
    assert config == manifest['configuration'], 'Frozen runtime config changed'
    assert sha(output / 'inputs/azure_source.jsonl') == manifest['input_source_sha256']
    traces = {}
    for name, meta in manifest['traces'].items():
        assert sha(meta['path']) == meta['sha256'], meta['path']
        traces[name] = read_trace(meta['path'])
    common_sources, results = None, []
    for job in selected_jobs(manifest, group):
        spec_path = output / 'runs' / job['id'] / 'execution.json'
        assert spec_path.is_file(), f'Job not started: {job["id"]}'
        spec = json.loads(spec_path.read_text(encoding='utf-8'))
        assert spec['config'] == config and spec['treatments'] == job['methods'], spec_path
        assert spec['traces'] == {manifest['traces'][p]['path']: manifest['traces'][p]['sha256'] for p in job['traces']}
        if common_sources is None:
            common_sources = spec['source_sha256']
        assert common_sources == spec['source_sha256'], f'Runtime differs: {spec_path}'
        if check_current_sources:
            for path, digest in spec['source_sha256'].items():
                assert sha(REPO / path) == digest, path
    for job, profile, method, path in planned_results(output, manifest, group):
        assert path.is_file(), f'Planned result missing: {path}'
        data = validate_result(path, traces[profile])
        if method == 'fcfs':
            assert data['attribution']['pressure_admission_deferrals'] == 0
        results.append(dict(result=path.as_posix(), sha256=sha(path), profile=profile, method=method,
                            requests=len(data['requests']), measured_requests=sum(not r['warmup'] for r in data['requests'])))
    receipt = dict(all_passed=True, group=group, full_plan_checked=group == 'all',
                   runs=len(results), planned_total=manifest['planned_runs'],
                   requests=sum(r['requests'] for r in results),
                   checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   current_sources_checked=check_current_sources, results=results)
    folder = output / 'analysis'
    folder.mkdir(exist_ok=True)
    (folder / f'audit_{group}.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'results'}))
    return receipt


@contextlib.contextmanager
def gpu_lock(config):
    import fcntl
    devices = re.sub(r'[^a-zA-Z0-9_-]', '_', str(config['server']['cuda_visible_devices']))
    path = Path(tempfile.gettempdir()) / f'my_vllm_motivation_gpu_{devices}.lock'
    with path.open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another motivation run holds {path}') from error
        yield


def run(output, manifest, group='all', dry_run=False):
    runner = PACKAGE / 'runtime/run_treatments.py'
    lock = contextlib.nullcontext() if dry_run else gpu_lock(manifest['configuration'])
    with lock:
        for job in selected_jobs(manifest, group):
            cmd = [sys.executable, str(runner), '--config', manifest['config'],
                   '--output-dir', str(output / 'runs' / job['id']),
                   '--replay-timeout-s', str(manifest['replay_timeout_s'])]
            for profile in job['traces']:
                cmd += ['--trace', manifest['traces'][profile]['path']]
            for method in job['methods']:
                cmd += ['--treatment', method]
            print('JOB', job['id'], flush=True)
            subprocess.run(cmd + (['--dry-run'] if dry_run else []), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'audit', 'analyze', 'reference', 'all'])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', '--root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--group', choices=['all', 'load_scan', 'threshold_compare'], default='all')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--plots', action='store_true')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--check-current-sources', action='store_true')
    args = parser.parse_args()
    os.chdir(REPO)
    if args.action == 'reference':
        from analysis import analyze
        output = PACKAGE / 'reference' if args.output == DEFAULT_OUTPUT else args.output
        analyze(output, args.plots, reference_index=PACKAGE / 'reference/accepted_results.json')
        return
    if args.action in ('prepare', 'run', 'all'):
        manifest = prepare(args.config, args.output)
        print(f"Prepared {len(manifest['traces'])} traces, {manifest['planned_runs']} planned runs", flush=True)
    if args.action in ('run', 'all'):
        run(args.output, manifest, args.group, args.dry_run)
    if args.dry_run:
        return
    if args.action in ('audit', 'all'):
        audit(args.output, args.group, args.check_current_sources or args.action == 'all')
    if args.action in ('analyze', 'all'):
        from analysis import analyze
        analyze(args.output, args.plots, args.allow_partial or (args.action == 'all' and args.group != 'all'))


if __name__ == '__main__':
    main()
