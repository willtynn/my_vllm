"""Audit paired traces and report TTFT goodput, stalls, and realized token overhead."""
import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def distribution(values):
    values = sorted(values)
    if not values:
        return {}
    return dict(mean=statistics.mean(values), maximum=values[-1], **{
        f'p{q}': values[max(0, math.ceil(q / 100 * len(values)) - 1)]
        for q in (50, 95, 99)})


def resource_window(data, lo, hi):
    samples = data['z_timeseries']
    times = [s['elapsed_s'] + data['measurement_start_s'] for s in samples]
    weights = [max(0, min(b, hi) - max(a, lo)) for a, b in zip(times, times[1:])]
    total = sum(weights)
    result = {'covered_s': total}
    for key in ('kv_cache_usage', 'running_requests', 'waiting_requests', 'admission_threshold', 'recompute_virtual_queue'):
        result[key + '_mean'] = (sum(w * s[key] for w, s in zip(weights, samples)) / total
                                 if total else None)
    for level in (.9, .95):
        result[f'kv_ge{level}_fraction'] = (sum(w for w, s in zip(weights, samples)
                                               if s['kv_cache_usage'] >= level) / total if total else None)
    inside = [s for t, s in zip(times, samples) if lo <= t <= hi]
    result['waiting_max'] = max((s['waiting_requests'] for s in inside), default=None)
    result['threshold_min'] = min((s['admission_threshold'] for s in inside), default=None)
    before = [s for t, s in zip(times, samples) if t <= hi]
    result['waiting_at_end'] = before[-1]['waiting_requests'] if before else None
    result['z_end'] = before[-1]['recompute_virtual_queue'] if before else None
    result['z_positive_fraction'] = (sum(w for w, s in zip(weights, samples)
                                         if s['recompute_virtual_queue'] > 0) / total if total else None)
    return result


def analyze_run(path, trace, metadata, method, run, parameters=None, ttft_slo_s=2.0):
    expected = {r['request_id']: r for r in trace}
    data = json.loads(path.read_text(encoding='utf-8'))
    assert len(data['requests']) == len(expected), path
    assert {r['request_id'] for r in data['requests']} == set(expected), path
    measured = []
    for r in data['requests']:
        src = expected[r['request_id']]
        for key in ('at_s', 'prompt_tokens', 'output_tokens', 'warmup'):
            assert r[key] == src[key], (path, key, r['request_id'])
        assert r['status'] == 200 and r['ttft_s'] is not None, path
        assert r.get('sse_gap_max_s') is not None, path
        if not r['warmup']:
            measured.append(r)
    ttft = [r['ttft_s'] + r['started_offset_s'] - r['at_s'] for r in measured]
    e2e = [r['finished_offset_s'] - r['at_s'] for r in measured]
    start = min(r['at_s'] for r in measured)
    finish = max(r['finished_offset_s'] for r in measured)
    last_arrival = max(r['at_s'] for r in measured)
    makespan = finish - start
    att = data['attribution']
    useful, recomputed, invalidated = [att[k] for k in
                                      ('useful_progress_tokens', 'recomputed_tokens', 'recompute_arrival_tokens')]
    assert useful > 0 and recomputed >= 0 and invalidated >= 0
    result = dict(run=run, method=method, result=str(path.as_posix()),
                  requests=len(measured), trace_sha256=metadata['sha256'],
                  ttft=distribution(ttft), e2e=distribution(e2e),
                  sse_max_gap=distribution([r['sse_gap_max_s'] for r in measured]),
                  sse_gap_gt1s_requests=sum(r['sse_gap_max_s'] > 1 for r in measured),
                  sse_gap_gt2s_requests=sum(r['sse_gap_max_s'] > 2 for r in measured),
                  dispatch_delay=distribution([r['started_offset_s'] - r['at_s'] for r in measured]),
                  ttft_pass_count=sum(t <= ttft_slo_s for t in ttft), makespan_s=makespan,
                  drain_s=finish - last_arrival, completion_rps=len(measured) / makespan,
                  preemptions=att['preemptions'], useful_tokens=useful,
                  recomputed_tokens=recomputed, invalidated_tokens=invalidated,
                  recompute_over_useful=recomputed / useful,
                  invalidation_over_useful=invalidated / useful,
                  recompute_fraction_of_scheduled=recomputed / (recomputed + useful),
                  full_window=resource_window(data, start, finish),
                  arrivals=resource_window(data, start, last_arrival),
                  arrivals_after_first10s=resource_window(data, min(start + 10, last_arrival), last_arrival))
    result['goodput_rps'] = result['ttft_pass_count'] / makespan
    result['ttft_pass_fraction'] = result['ttft_pass_count'] / len(measured)
    if parameters is None:
        parameters = {'static_threshold': int(method[6:]) / 100 if method.startswith('static') and method[6:].isdigit() else None,
                      'beta': int(method[9:]) / 100 if method.startswith('full_beta') and method[9:].isdigit() else None}
    result['static_threshold'] = parameters.get('static_threshold')
    result['beta'] = parameters.get('beta')
    if 'period_s' in metadata.get('profile', {}):
        cohorts = defaultdict(list)
        period = metadata['profile']['period_s']
        for r in measured:
            index = int((r['at_s'] - metadata['measurement_start_s']) / period)
            cohorts[index].append(r)
        result['burst_cohorts'] = [dict(index=i, requests=len(rs), ttft_pass_count=sum(
            r['ttft_s'] + r['started_offset_s'] - r['at_s'] <= ttft_slo_s for r in rs))
            for i, rs in sorted(cohorts.items())]
    return result
