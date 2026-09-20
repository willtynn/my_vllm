"""Immutable Azure/capacity inputs and FCFS-confirmed alternating workloads."""
import bisect
import copy
import json
import math
from pathlib import Path

import yaml

from common import (REPO, AZURE_LLM_SOURCES, ensure_source, load_azure_csv,
                    freeze, freeze_json, sha, require, read_trace, make_trace,
                    sources, load_config, load_json, window_metrics)


def write_trace(path, rows, max_length):
    require(all(r['prompt_tokens'] + r['output_tokens'] <= max_length for r in rows),
            f'{path}: request exceeds max_model_len={max_length}; increase it, do not truncate')
    freeze(path, ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))
    return read_trace(path)


def metadata(path, group, phases):
    rows = read_trace(path)
    measured = [r for r in rows if not r['warmup']]
    return dict(path=path.as_posix(), sha256=sha(path), group=group, phases=phases,
                requests=len(rows), measured_requests=len(measured),
                measurement_start_s=measured[0]['at_s'], last_arrival_s=rows[-1]['at_s'])


def check_timeout(config, traces):
    minimum = max(t['last_arrival_s'] for t in traces.values()) + config['replay']['timeout_s'] + 60
    require(config['experiment']['replay_timeout_s'] >= minimum,
            f'replay_timeout_s must be at least {math.ceil(minimum)} for arrivals plus request timeout and cleanup margin')


def candidates(rows, settings):
    """Rank workload descriptors, not treatment outcomes or threshold choices."""
    measured = [r for r in rows if not r['warmup']]
    first, last = measured[0]['at_s'], measured[-1]['at_s']
    width, prelude = settings['window_s'], settings['prelude_s']
    starts = settings['manual_starts_s']
    if not starts:
        lo = math.ceil((first + prelude) / settings['stride_s']) * settings['stride_s']
        starts = [lo + i*settings['stride_s']
                  for i in range(max(0, math.floor((last-lo-width)/settings['stride_s'])+1))]
    out = []
    for start in starts:
        end = start + width
        require(start-prelude >= first and end <= last, 'Candidate extends outside measured Azure arrivals')
        block = [r for r in measured if start <= r['at_s'] < end]
        if len(block) < settings['min_requests']:
            continue
        out.append(dict(start_s=start, end_s=end, slice_start_s=start-prelude,
                        requests=len(block), input_tokens_per_s=sum(r['prompt_tokens'] for r in block)/width,
                        output_tokens_per_s=sum(r['output_tokens'] for r in block)/width,
                        long_output_fraction=sum(r['output_tokens'] >= settings['long_output_tokens'] for r in block)/len(block)))
    require(out, 'No candidate windows; review Azure scale, window duration and min_requests')
    keys = ('input_tokens_per_s', 'output_tokens_per_s', 'long_output_fraction')
    for row in out:
        row['workload_rank_score'] = sum(
            bisect.bisect_right(sorted(r[k] for r in out), row[k]) / len(out) for k in keys)/len(keys)
    return sorted(out, key=lambda r: (-r['workload_rank_score'], r['start_s']))


def prepare(config_path, output):
    config = load_config(config_path)
    output = output.resolve()
    freeze(output / 'input_config.yaml', Path(config_path).read_bytes())
    freeze_json(output / 'source_sha256.json', sources())
    w, limit = config['workloads'], config['server']['args']['max_model_len']
    source = output / 'inputs/azure_source.csv'
    if not source.exists():
        original = Path(w['azure']['source_csv'])
        if not original.is_absolute():
            original = REPO / original
        ensure_source('conversation', original)
        freeze(source, original.read_bytes())
    require(sha(source) == AZURE_LLM_SOURCES['conversation']['sha256'], 'Pinned Azure CSV hash mismatch')
    a = w['azure']
    original = load_azure_csv(source)
    block = original[a['window_start']:a['window_start']+a['request_count']]
    require(len(block) == a['request_count'], 'Azure source has too few rows')
    rows = [dict(request_id=f'azure-conversation-{r.source_index:06d}',
                 at_s=round((r.timestamp-block[0].timestamp).total_seconds()/a['arrival_scale'], 8),
                 prompt_tokens=r.prompt_tokens, output_tokens=r.output_tokens,
                 warmup=i < a['warmup_requests'], phase='azure') for i,r in enumerate(block)]
    azure_path = output / 'workload/azure.jsonl'
    write_trace(azure_path, rows, limit)
    azure_meta = metadata(azure_path, 'azure', [dict(name='azure', kind='azure',
        start_s=rows[a['warmup_requests']]['at_s'], end_s=rows[-1]['at_s']+1e-6)])
    azure_meta.update(window_start=a['window_start'], arrival_scale=a['arrival_scale'])
    c = w['capacity']
    capacity_path = output / 'workload/capacity_knee.jsonl'
    make_trace(c['profile'], c['requests']-c['warmup_requests'], c['warmup_requests'],
               c['seed'], capacity_path, max_model_len=limit)
    capacity_rows = read_trace(capacity_path)
    start = c['warmup_requests']/10+2
    capacity_meta = metadata(capacity_path, 'capacity', [dict(name=c['profile']['name'], kind='capacity',
        start_s=start, end_s=max(capacity_rows[-1]['at_s']+1e-6, start+(c['requests']-c['warmup_requests'])/c['profile']['rps']))])
    runtime = {k: copy.deepcopy(config[k]) for k in ('schema_version', 'model', 'server', 'replay', 'treatments')}
    freeze(output / 'runtime_config.yaml', yaml.safe_dump(runtime, sort_keys=False))
    freeze_json(output / 'candidates.json', candidates(rows, w['selection']))
    prepared = dict(configuration=config, runtime_config=(output/'runtime_config.yaml').as_posix(),
                    source_csv_sha256=sha(source), candidate_sha256=sha(output/'candidates.json'),
                    traces={'azure':azure_meta, 'capacity_knee':capacity_meta})
    check_timeout(config, prepared['traces'])
    freeze_json(output / 'prepared.json', prepared)
    return prepared


def select_windows(output, data, evidence_path):
    prepared = load_json(output / 'prepared.json')
    settings = prepared['configuration']['workloads']['selection']
    assessed = []
    for candidate in load_json(output / 'candidates.json'):
        observed = window_metrics(data, candidate['start_s'], candidate['end_s'], settings['kv_usage_level'])
        accepted = (observed['coverage'] >= settings['min_sample_coverage']
                    and observed['high_kv_fraction'] >= settings['min_high_kv_fraction']
                    and (observed['waiting_requests_mean'] >= settings['min_waiting_mean']
                         or observed['preemptions_delta'] >= settings['min_preemptions']))
        assessed.append(dict(candidate, observed=observed, pressure_confirmed=accepted))
    chosen = []
    for row in assessed:
        if row['pressure_confirmed'] and all(row['slice_start_s'] >= old['end_s'] or row['end_s'] <= old['slice_start_s'] for old in chosen):
            chosen.append(row)
        if len(chosen) == settings['count']:
            break
    # Write the complete evidence even if selection fails; never weaken criteria silently.
    (output/'selection_diagnostics.json').write_text(json.dumps(assessed, indent=2)+'\n', encoding='utf-8')
    require(len(chosen) == settings['count'],
            f'Only {len(chosen)} non-overlapping FCFS-confirmed windows; inspect selection_diagnostics.json. '
            'Adjust the input configuration explicitly and use a new output directory.')
    chosen.sort(key=lambda r:r['start_s'])
    result = dict(azure_sha256=prepared['traces']['azure']['sha256'],
                  evidence_path=evidence_path.as_posix(), evidence_sha256=sha(evidence_path),
                  candidate_sha256=sha(output/'candidates.json'), selected=chosen,
                  rule='Workload-rank ordering, filtered by FCFS pressure; no comparison between methods')
    freeze_json(output / 'selection.json', result)
    return result


def build_mixed(output):
    prepared = load_json(output / 'prepared.json')
    selection = load_json(output / 'selection.json')
    require(sha(selection['evidence_path']) == selection['evidence_sha256'], 'Selection evidence changed')
    require(sha(output/'candidates.json') == selection['candidate_sha256'], 'Candidate list changed')
    require(selection['azure_sha256'] == prepared['traces']['azure']['sha256'], 'Selection Azure hash differs')
    config = prepared['configuration']
    c, m = config['workloads']['capacity'], config['workloads']['mixed']
    azure = read_trace(prepared['traces']['azure']['path'])
    limit, traces = config['server']['args']['max_model_len'], dict(prepared['traces'])
    count = len(selection['selected'])
    # Same capacity blocks and random lengths for all order variants.
    capacity_blocks = []
    for i in range(count+1):
        path = output / f'inputs/capacity_block_{i}.jsonl'
        make_trace(c['profile'], math.ceil(m['capacity_phase_s']*c['profile']['rps']), 0,
                   m['seed']+2*i, path, max_model_len=limit)
        capacity_blocks.append([dict(r, at_s=round(r['at_s']-2, 8)) for r in read_trace(path)
                                if r['at_s']-2 < m['capacity_phase_s']])
    for variant, order in enumerate(m['orders']):
        name = 'mixed' if variant == 0 else f'mixed_{variant+1:02d}'
        rows = [dict(request_id=f'{name}-warmup-{i}', at_s=i/10, prompt_tokens=128,
                     output_tokens=32, warmup=True, phase='warmup') for i in range(m['warmup_requests'])]
        cursor, phases = m['warmup_requests']/10+2, []
        for i in range(count+1):
            phase = f'capacity_{i}'
            end = round(cursor + m['capacity_phase_s'], 8)
            phases.append(dict(name=phase, kind='capacity', start_s=cursor, end_s=end))
            rows.extend(dict(r, request_id=f'{name}/{phase}/{r["request_id"]}', at_s=round(cursor+r['at_s'],8),
                             warmup=False, phase=phase) for r in capacity_blocks[i])
            cursor = end
            if i == count:
                break
            index = order[i]
            window = selection['selected'][index]
            lo, hi = window['slice_start_s'], window['end_s']
            phase = f'azure_{i}_window_{index}'
            end = round(cursor+hi-lo, 8)
            phases.append(dict(name=phase, kind='azure', start_s=cursor, end_s=end,
                               source_start_s=lo, source_end_s=hi,
                               pressure_start_s=round(cursor+window['start_s']-lo, 8)))
            block = [r for r in azure if lo <= r['at_s'] < hi]
            rows.extend(dict(r, source_request_id=r['request_id'], request_id=f'{name}/{phase}/{r["request_id"]}',
                             at_s=round(cursor+r['at_s']-lo,8), warmup=False, phase=phase) for r in block)
            cursor = end
        path = output / f'workload/{name}.jsonl'
        write_trace(path, rows, limit)
        traces[name] = metadata(path, 'mixed', phases)
        traces[name]['window_order'] = order
    manifest = dict(prepared, traces=traces, selection_sha256=sha(output/'selection.json'))
    check_timeout(config, traces)
    freeze_json(output / 'manifest.json', manifest)
    return manifest
