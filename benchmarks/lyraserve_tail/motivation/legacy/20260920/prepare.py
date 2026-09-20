"""Freeze the motivation experiment inputs; never overwrite a changed input."""
import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kv_threshold_sweep'))
from generate_suite import generate, write_frozen


def prepare(plan_path, output):
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    scales = plan['azure']['scales']
    order = plan['azure']['execution_order']
    assert scales and all(math.isfinite(s) and s > 0 for s in scales)
    assert len(set(scales)) == len(scales)
    assert len(order) == len(scales) and set(order) == set(scales)
    assert math.isfinite(plan['azure']['source_scale']) and plan['azure']['source_scale'] > 0
    names = [p['name'] for p in plan['synthetic']['profiles']]
    assert len(set(names)) == len(names)
    for stage in ('synthetic_methods','repeat_methods'):
        assert set(plan[stage]) <= set(names)
        for methods in plan[stage].values():
            assert methods and len(set(methods)) == len(methods)
    output.mkdir(parents=True, exist_ok=True)
    write_frozen(output / 'plan.json', json.dumps(plan, indent=2))
    config = yaml.safe_load(Path(plan['base_config']).read_text(encoding='utf-8'))
    config['server']['port'] = 8025
    config['treatments'] = {'fcfs': {'scheduling_policy': 'fcfs'}}
    source = Path(plan['azure']['source'])
    original = [json.loads(s) for s in source.read_text().splitlines()]
    assert len(original) == 1200
    assert isinstance(plan['azure']['warmup_requests'],int) and 0 <= plan['azure']['warmup_requests'] < len(original)
    assert len({r['request_id'] for r in original}) == len(original)
    assert max(r['prompt_tokens'] + r['output_tokens'] for r in original) <= 8192
    azure = output / 'azure'
    azure.mkdir(exist_ok=True)
    cfg = azure / 'config.yaml'
    write_frozen(cfg, yaml.safe_dump(config, sort_keys=False))
    suite = dict(config=cfg.as_posix(), static_treatments=[], beta_treatments=[],
                 design=dict(static_thresholds=[], beta_values=[], near_optimal_relative_loss=.05),
                 source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), traces={})
    for scale in plan['azure']['scales']:
        name = 'azure_s' + str(scale).replace('.', 'p')
        rows = []
        for i, r in enumerate(original):
            rows.append(dict(r, at_s=round(r['at_s'] * plan['azure']['source_scale'] / scale, 8),
                             warmup=i < plan['azure']['warmup_requests'], phase=name))
        assert all(a['at_s'] < b['at_s'] for a, b in zip(rows, rows[1:]))
        path = azure / 'workload' / (name + '.jsonl')
        path.parent.mkdir(exist_ok=True)
        write_frozen(path, ''.join(json.dumps(r) + '\n' for r in rows))
        measured = [r for r in rows if not r['warmup']]
        suite['traces'][name] = {'validation': dict(path=path.as_posix(), scale=scale,
            requests=len(rows), measured_requests=len(measured), measurement_start_s=measured[0]['at_s'],
            last_arrival_s=rows[-1]['at_s'], sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            offered_rps=(len(measured) - 1) / (measured[-1]['at_s'] - measured[0]['at_s']))}
    write_frozen(azure / 'suite.json', json.dumps(suite, indent=2))
    design = copy.deepcopy(plan['synthetic'])
    design_path = output / 'synthetic_design.json'
    write_frozen(design_path, json.dumps(design, indent=2))
    generate(design_path, Path(plan['base_config']), output / 'synthetic')
    print(output / 'plan.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=Path('benchmarks/lyraserve_tail/motivation/plan.json'))
    p.add_argument('--output', type=Path, default=Path('benchmark_results/4090/motivation_20260920'))
    a = p.parse_args()
    prepare(a.plan, a.output)
