"""Shared inputs and validation. Reuse the existing replay/server implementation."""
import json
import math
import sys
from pathlib import Path

import yaml

PACKAGE = Path(__file__).resolve().parent
LYRA = PACKAGE.parent
REPO = LYRA.parents[1]
RUNTIME = LYRA / 'motivation/runtime'
sys.path.insert(0, str(LYRA))
sys.path.insert(0, str(RUNTIME))

from checks import freeze, freeze_json, sha, validate_result as legacy_validate
from metrics import analyze_run, distribution
from server import server_command, replay_command, _wait_for_server, _stop_server
from tracegen import make_trace
from convert_azure_llm_trace import AZURE_LLM_SOURCES, ensure_source, load_azure_csv

DEFAULT_CONFIG = PACKAGE / 'configs/4090.yaml'
BASELINES = ['fcfs', 'ema_utilization', 'concur_aimd', 'bidkv', 'oracle_rate_limited']
SAMPLE_FIELDS = ('kv_cache_usage', 'running_requests', 'waiting_requests',
                 'admission_threshold', 'recompute_virtual_queue', 'preemptions',
                 'recomputed_tokens', 'useful_progress_tokens')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, name, minimum=0, integer=False, strict=False):
    require(not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value), f'{name} must be finite')
    require(value > minimum if strict else value >= minimum, f'Invalid {name}: {value}')
    if integer:
        require(isinstance(value, int), f'{name} must be an integer')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sources():
    paths = list(PACKAGE.glob('*.py')) + list(RUNTIME.glob('*.py'))
    paths += [LYRA / 'convert_azure_llm_trace.py',
              REPO / 'vllm/v1/core/sched/scheduler.py',
              REPO / 'vllm/config/scheduler.py', REPO / 'vllm/v1/core/sched/request_queue.py']
    return {p.relative_to(REPO).as_posix(): sha(p) for p in sorted(paths)}


def read_trace(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
    require(rows and len({r['request_id'] for r in rows}) == len(rows), f'Duplicate/empty trace: {path}')
    for r in rows:
        number(r['at_s'], 'arrival time')
        number(r['prompt_tokens'], 'prompt tokens', 1, True)
        number(r['output_tokens'], 'output tokens', 1, True)
        require(isinstance(r['warmup'], bool), 'warmup must be boolean')
    # Preserve simultaneous arrivals instead of inventing interarrival jitter.
    require(all(a['at_s'] <= b['at_s'] for a, b in zip(rows, rows[1:])), 'Unordered arrivals')
    require(any(not r['warmup'] for r in rows), 'No measured requests')
    return rows


def validate_result(path, trace):
    data = legacy_validate(path, trace)
    require(math.isclose(data['measurement_start_s'], min(r['at_s'] for r in trace if not r['warmup']), abs_tol=1e-6),
            'Measurement start differs from trace')
    for row in data['requests']:
        require(row['started_offset_s'] >= row['at_s'] - 1e-3, 'Request dispatched before arrival')
        require(row['finished_offset_s'] >= row['started_offset_s'] + row['ttft_s'] - 1e-6,
                'Completion precedes first token')
    times = []
    for sample in data['z_timeseries']:
        number(sample['elapsed_s'], 'sample time', -1e-6)
        times.append(sample['elapsed_s'])
        for key in SAMPLE_FIELDS:
            number(sample.get(key), f'metric {key}')
    require(all(a <= b for a, b in zip(times, times[1:])), 'Unordered resource samples')
    for key in ('preemptions', 'recomputed_tokens', 'useful_progress_tokens',
                'recompute_arrival_tokens', 'pressure_admission_deferrals'):
        number(data['attribution'].get(key), f'attribution {key}')
    require(data['attribution']['useful_progress_tokens'] > 0, 'Missing useful progress')
    return data


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    require(config['schema_version'] == 1, 'Unsupported schema_version')
    exp, work = config['experiment'], config['workloads']
    methods = exp['methods']
    require(len(set(methods)) == len(methods) and set(BASELINES) <= set(methods), 'Five required baselines must be present')
    require(set(methods) == set(config['treatments']), 'methods and treatments differ')
    for name, treatment in config['treatments'].items():
        require(name.replace('_', '').isalnum(), 'Invalid method name')
        require(treatment['scheduling_policy'] != 'static_threshold', 'Fixed-threshold baselines are excluded')
        # Shared resources may only be configured under server.args.
        allowed = ('baseline_', 'lyraserve_tail_', 'capacity_preemption_policy')
        require(all(k.startswith(allowed) for k in treatment.get('args', {})), 'Treatment overrides shared server resources')
    for name in BASELINES:
        expected = 'fcfs' if name == 'bidkv' else name
        require(config['treatments'][name]['scheduling_policy'] == expected, f'Wrong policy for {name}')
    require(config['treatments']['bidkv'].get('args', {}).get('capacity_preemption_policy') == 'bidkv', 'Missing BidKV policy')
    number(exp['repetitions'], 'repetitions', 1, True)
    number(exp['order_seed'], 'order_seed', 0, True)
    number(exp['replay_timeout_s'], 'replay_timeout_s', strict=True)
    number(config['replay']['ttft_slo_s'], 'ttft_slo_s', strict=True)
    require(config['replay']['warmup_requests'] == 0, 'Use trace warmup flags')
    for key in ('timeout_s', 'metrics_sample_interval_s'):
        number(config['replay'][key], key, strict=True)
    for key in ('max_model_len', 'num_gpu_blocks_override', 'block_size', 'max_num_seqs', 'max_num_batched_tokens'):
        number(config['server']['args'][key], key, 1, True)
    a, c, s, m = [work[k] for k in ('azure', 'capacity', 'selection', 'mixed')]
    number(a['window_start'], 'window_start', 0, True)
    number(a['request_count'], 'request_count', 2, True)
    number(a['arrival_scale'], 'arrival_scale', strict=True)
    for section in (a, c, m):
        number(section['warmup_requests'], 'warmup_requests', 0, True)
    number(c['requests'], 'capacity requests', 2, True)
    require(a['warmup_requests'] < a['request_count'] and c['warmup_requests'] < c['requests'], 'Too many warmup requests')
    number(c['seed'], 'capacity seed', 0, True)
    number(m['seed'], 'mixed seed', 0, True)
    p = c['profile']
    for key in ('rps',):
        number(p[key], key, strict=True)
    require(0 <= p['arrival_jitter'] < .5 and 0 <= p['length_jitter'] < 1, 'Invalid jitter')
    require(p['types'], 'Empty length distribution')
    for kind in p['types']:
        number(kind['weight'], 'weight', strict=True)
        number(kind['prompt_tokens'], 'prompt_tokens', 1, True)
        number(kind['output_tokens'], 'output_tokens', 1, True)
    number(s['count'], 'selection count', 1, True)
    for key in ('window_s', 'stride_s'):
        number(s[key], key, strict=True)
    for key in ('prelude_s', 'min_waiting_mean', 'min_preemptions'):
        number(s[key], key)
    for key in ('min_requests', 'long_output_tokens'):
        number(s[key], key, 1, True)
    for key in ('kv_usage_level', 'min_high_kv_fraction', 'min_sample_coverage'):
        require(0 < s[key] <= 1, f'{key} must be in (0,1]')
    require(s['min_waiting_mean'] > 0 and s['min_preemptions'] > 0, 'Pressure evidence must be positive')
    require(not s['manual_starts_s'] or len(s['manual_starts_s']) == s['count'], 'Manual starts must match count')
    for start in s['manual_starts_s']:
        number(start, 'manual start')
    number(m['capacity_phase_s'], 'capacity_phase_s', strict=True)
    require(m['capacity_phase_s'] * p['rps'] >= 1, 'Empty capacity phase')
    require(m['orders'] and len({tuple(o) for o in m['orders']}) == len(m['orders']), 'Empty/duplicate mixed orders')
    require(all(sorted(o) == list(range(s['count'])) for o in m['orders']), 'Each order must use every selected window once')
    return config


def window_metrics(data, lo, hi, level=.9):
    """Time-weighted left-hold gauges; counter changes use samples inside the window."""
    samples = data['z_timeseries']
    times = [s['elapsed_s'] + data['measurement_start_s'] for s in samples]
    weights = [max(0., min(b, hi) - max(a, lo)) for a, b in zip(times, times[1:])]
    covered = sum(weights)
    result = {'covered_s': covered, 'coverage': covered / (hi-lo)}
    for key in SAMPLE_FIELDS[:5]:
        result[key + '_mean'] = sum(w*s[key] for w, s in zip(weights, samples))/covered if covered else None
    result['high_kv_fraction'] = sum(w for w,s in zip(weights,samples) if s['kv_cache_usage'] >= level)/covered if covered else None
    inside = [s for t,s in zip(times,samples) if lo <= t < hi]
    for key in SAMPLE_FIELDS[5:]:
        result[key + '_delta'] = max(0., inside[-1][key]-inside[0][key]) if len(inside) >= 2 else 0.
    return result
