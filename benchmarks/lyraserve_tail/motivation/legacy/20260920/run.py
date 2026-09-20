"""Run frozen motivation jobs serially, resuming only matching complete results."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def jobs(root, part):
    plan = json.loads((root / 'plan.json').read_text())
    base = [sys.executable, 'benchmarks/lyraserve_tail/kv_plateau/run.py', '--replay-timeout-s', '1800']
    if part in ('azure', 'all'):
        suite = json.loads((root / 'azure/suite.json').read_text())
        command = base + ['--config', suite['config'], '--treatment', 'fcfs',
                          '--output-dir', str(root / 'azure/repeat_01')]
        for scale in plan['azure']['execution_order']:
            key = 'azure_s' + str(scale).replace('.', 'p')
            command += ['--trace', suite['traces'][key]['validation']['path']]
        yield command
    if part in ('synthetic', 'repeat', 'all'):
        suite = json.loads((root / 'synthetic/suite.json').read_text())
        stages = [('repeat_01', 'synthetic_methods'), ('repeat_02', 'repeat_methods')]
        if part == 'synthetic': stages = stages[:1]
        if part == 'repeat': stages = stages[1:]
        for tag, key in stages:
            for profile, methods in plan[key].items():
                command = base + ['--config', suite['config'],
                    '--trace', suite['traces'][profile]['validation']['path'],
                    '--output-dir', str(root / 'synthetic' / tag / profile)]
                for method in methods:
                    command += ['--treatment', method]
                yield command


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('benchmark_results/4090/motivation_20260920'))
    p.add_argument('--part', choices=['azure', 'synthetic', 'repeat', 'all'], default='all')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    for command in jobs(a.root, a.part):
        print('JOB', json.dumps(command), flush=True)
        subprocess.run(command + (['--dry-run'] if a.dry_run else []), check=True)
