"""Require every job in the frozen plan, then audit runtime and request integrity."""
import argparse
import json
import sys
from pathlib import Path

from run import jobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kv_threshold_sweep'))
from audit_suite import audit


def complete_plan(root, current_sources=False):
    expected = []
    for command in jobs(root, 'all'):
        output = Path(command[command.index('--output-dir') + 1])
        methods = [command[i+1] for i, token in enumerate(command) if token == '--treatment']
        traces = [command[i+1] for i, token in enumerate(command) if token == '--trace']
        assert (output/'execution.json').exists(), f'Job not started: {output}'
        for trace in traces:
            for method in methods:
                result = output / method / (Path(trace).stem + '.json')
                assert result.exists(), f'Planned result missing: {result}'
                expected.append(result.as_posix())
    suites=[root/'azure/suite.json',root/'synthetic/suite.json']
    supplement=root/'supplement_plan.json'
    if supplement.exists():
        spec=json.loads(supplement.read_text())
        suite=json.loads((root/'supplement/suite.json').read_text())
        suites.append(root/'supplement/suite.json')
        for profile,methods in spec['methods'].items():
            output=root/'supplement/repeat_01'/profile
            assert (output/'execution.json').exists(),f'Job not started: {output}'
            name=Path(suite['traces'][profile]['validation']['path']).stem+'.json'
            for method in methods:
                result=output/method/name
                assert result.exists(),f'Planned result missing: {result}'
                expected.append(result.as_posix())
    receipt = root / 'analysis/completion_audit.json'
    audit(suites, receipt, current_sources)
    data = json.loads(receipt.read_text())
    assert {r['result'] for r in data['results']} == set(expected), 'Plan and executions differ'
    data.update(full_plan_checked=True, planned_runs=len(expected))
    receipt.write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(f'Complete plan verified: {len(expected)} runs')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('benchmark_results/4090/motivation_20260920'))
    p.add_argument('--check-current-sources', action='store_true')
    a = p.parse_args()
    complete_plan(a.root, a.check_current_sources)
