"""Compare fixed admission thresholds on a frozen Azure trace, in alternating order."""
import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kv_threshold_sweep'))
from audit_suite import audit
from generate_suite import write_frozen


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    original = json.loads(args.source_suite.read_text(encoding='utf-8'))
    meta = copy.deepcopy(original['traces'][args.profile]['validation'])
    source = Path(meta['path'])
    assert sha(source) == meta['sha256'], 'Source trace changed'
    assert args.repeats > 0
    assert args.thresholds and len(set(args.thresholds)) == len(args.thresholds)
    assert all(math.isfinite(x) and 0 < x <= 1 for x in args.thresholds)
    methods = ['static' + format(x * 100, '.8g').replace('.', 'p') for x in args.thresholds]
    assert len(set(methods)) == len(methods)
    args.root.mkdir(parents=True, exist_ok=True)
    trace = args.root / 'workload' / source.name
    trace.parent.mkdir(exist_ok=True)
    if trace.exists():
        assert trace.read_bytes() == source.read_bytes(), 'Frozen trace changed'
    else:
        trace.write_bytes(source.read_bytes())
    meta['path'] = trace.as_posix()
    config = yaml.safe_load(Path(original['config']).read_text(encoding='utf-8'))
    config['treatments'] = {
        method: dict(scheduling_policy='static_threshold',
                     args=dict(lyraserve_tail_admission_upper_ratio=threshold))
        for method, threshold in zip(methods, args.thresholds, strict=True)}
    cfg = args.root / 'config.yaml'
    write_frozen(cfg, yaml.safe_dump(config, sort_keys=False))
    suite = dict(config=cfg.as_posix(), static_treatments=methods, beta_treatments=[],
                 design=dict(static_thresholds=args.thresholds, beta_values=[],
                             near_optimal_relative_loss=.05),
                 traces={args.profile: {'validation': meta}})
    write_frozen(args.root / 'suite.json', json.dumps(suite, indent=2))
    jobs = [dict(repeat=f'repeat_{i + 1:02d}',
                 treatments=methods if i % 2 == 0 else list(reversed(methods)))
            for i in range(args.repeats)]
    plan = dict(source_suite=args.source_suite.as_posix(), profile=args.profile,
                trace_sha256=meta['sha256'], jobs=jobs,
                replay_timeout_s=args.replay_timeout_s,
                primary_metric='TTFT <= 2 s goodput, measured from planned arrival',
                secondary_metrics=['generation gaps', 'recomputation', 'completion rate'])
    assert config['replay']['ttft_slo_s'] == 2.0
    write_frozen(args.root / 'plan.json', json.dumps(plan, indent=2))
    return suite, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-suite', type=Path,
                        default=Path('benchmark_results/4090/motivation_20260920/azure/suite.json'))
    parser.add_argument('--profile', default='azure_s0p4')
    parser.add_argument('--root', type=Path,
                        default=Path('benchmark_results/4090/azure_s0p4_threshold_20260920'))
    parser.add_argument('--thresholds', type=float, nargs='+', default=[.90, .99])
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--replay-timeout-s', type=float, default=1800)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    suite, plan = prepare(args)
    if args.prepare_only:
        print(args.root / 'plan.json')
        return
    trace = suite['traces'][args.profile]['validation']['path']
    for job in plan['jobs']:
        cmd = [sys.executable, 'benchmarks/lyraserve_tail/kv_plateau/run.py',
               '--config', suite['config'], '--trace', trace,
               '--output-dir', str(args.root / job['repeat']),
               '--replay-timeout-s', str(args.replay_timeout_s)]
        for method in job['treatments']:
            cmd += ['--treatment', method]
        print('JOB', json.dumps(job), flush=True)
        subprocess.run(cmd + (['--dry-run'] if args.dry_run else []), check=True)
    if args.dry_run:
        return
    expected = {args.root / job['repeat'] / method / (Path(trace).stem + '.json')
                for job in plan['jobs'] for method in job['treatments']}
    assert all(p.is_file() for p in expected), 'Planned results missing'
    audit([args.root / 'suite.json'], args.root / 'analysis/completion_audit.json', True)
    receipt = json.loads((args.root / 'analysis/completion_audit.json').read_text())
    assert {Path(r['result']) for r in receipt['results']} == expected
    # Historical FCFS is a separate reference; verify its experimental invariants.
    reference = json.loads((args.source_suite.parent / 'repeat_01/execution.json').read_text())
    current = json.loads((args.root / plan['jobs'][0]['repeat'] / 'execution.json').read_text())
    assert reference['source_sha256'] == current['source_sha256']
    assert ({k: v for k, v in reference['config'].items() if k != 'treatments'} ==
            {k: v for k, v in current['config'].items() if k != 'treatments'})
    assert plan['trace_sha256'] in reference['traces'].values()
    historical = args.source_suite.parent / 'repeat_01/fcfs' / (Path(trace).stem + '.json')
    (args.root / 'analysis/reference_audit.json').write_text(json.dumps(dict(
        all_passed=True, reference_result=historical.as_posix(), sha256=sha(historical),
        same_runtime_sources=True, same_server_and_replay=True,
        same_trace_sha256=plan['trace_sha256'], expected_new_runs=len(expected)), indent=2))
    print('COMPARISON COMPLETE', flush=True)


if __name__ == '__main__':
    main()
