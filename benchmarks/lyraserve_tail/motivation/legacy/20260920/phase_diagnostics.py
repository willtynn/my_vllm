"""Describe observed queue state before each burst; no causal attribution."""
import argparse
import bisect
import json
import statistics
from pathlib import Path


def analyze(root):
    summary = json.loads((root / 'analysis/summary.json').read_text())
    metadata = {}
    for part in ('synthetic', 'supplement'):
        path = root / part / 'suite.json'
        if path.exists():
            metadata.update({k: v['validation'] for k, v in json.loads(path.read_text())['traces'].items()})
    rows = []
    for row in summary['rows']:
        meta = metadata.get(row['profile'], {})
        p = meta.get('profile', {})
        if 'active_periods' not in p or row['method'] not in ('static90', 'static99'):
            continue
        window = row['common_window']
        if not window:
            continue
        data = json.loads(Path(row['result']).read_text())
        samples = data['z_timeseries']
        times = [s['elapsed_s'] + data['measurement_start_s'] for s in samples]
        origin, period = meta['measurement_start_s'], p['period_s']
        cycle = period * (p['active_periods'] + p['idle_periods'])
        assert 192 % cycle == 0
        for slot in range(p['active_periods']):
            observations = []
            for train in range(int(192 / cycle)):
                nominal_arrival = origin + train * cycle + slot * period
                index = bisect.bisect_left(times, nominal_arrival) - 1
                # The first measured burst has no preceding measurement sample.
                if index < 0:
                    continue
                age = nominal_arrival - times[index]
                if age > .5:
                    raise ValueError(f'Missing fresh pre-burst sample: {row["result"]}, {age}s')
                s = samples[index]
                old = [q for q in data['requests'] if q['at_s'] < nominal_arrival
                       and q['finished_offset_s'] >= nominal_arrival]
                observations.append(dict(train=train, sample_age_s=age,
                    kv=s['kv_cache_usage'], running=s['running_requests'], waiting=s['waiting_requests'],
                    old_pending=len(old), old_completed_within_2s=sum(q['finished_offset_s'] < nominal_arrival+2 for q in old)))
            rows.append(dict(profile=row['profile'], run=row['run'], method=row['method'], slot=slot+1,
                observations=observations,
                means={k: statistics.mean(s[k] for s in observations) for k in
                       ('kv', 'running', 'waiting', 'sample_age_s', 'old_pending', 'old_completed_within_2s')}
                    if observations else None))
    output = root / 'analysis'
    (output / 'phase_diagnostics.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    text = ['# 突发到来前的残留状态', '',
        '取每次名义突发开始前最近一条服务端采样（间隔不超过 0.5 秒），对前 192 秒的完整 train 求均值。',
        '这是采样状态，不是请求级耗时分解。首个测量突发缺少前序采样，故第 1 次突发的样本数较少。', '',
        '另按客户端原始完成时间统计：突发到来前已到达但尚未完成的旧请求数，以及这些旧请求在本次突发开始后 2 秒内的完成数。'
        '后者是统一时间窗口，并非为突发内每个请求分别计算的截止时间。', '',
        '|Trace|轮次|方法|组内突发|样本数|KV占用均值|RUNNING均值|WAITING均值|样本距到达均值(s)|旧请求未完成均值|旧请求随后2s完成均值|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        m = r['means']
        if m:
            text.append(f"|{r['profile']}|{r['run']}|{r['method']}|{r['slot']}|{len(r['observations'])}|"
                        f"{100*m['kv']:.1f}%|{m['running']:.2f}|{m['waiting']:.2f}|{m['sample_age_s']:.3f}|"
                        f"{m['old_pending']:.2f}|{m['old_completed_within_2s']:.2f}|")
    path = output / 'phase_diagnostics.md'
    path.write_text('\n'.join(text)+'\n', encoding='utf-8')
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('benchmark_results/4090/motivation_20260920'))
    analyze(parser.parse_args().root)
