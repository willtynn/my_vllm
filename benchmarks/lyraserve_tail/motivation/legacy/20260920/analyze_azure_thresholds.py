"""Compare completed fixed-threshold repeats with a separately labelled historical FCFS run."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kv_threshold_sweep'))
from analyze_suite import analyze_run, distribution, resource_window


def ttft(request):
    return request['ttft_s'] + request['started_offset_s'] - request['at_s']


def counter_window(data, lo, hi):
    samples = [s for s in data['z_timeseries'] if lo <= s['elapsed_s'] + data['measurement_start_s'] <= hi]
    assert len(samples) >= 2
    first, last = samples[0], samples[-1]
    delta = {key: last[key] - first[key] for key in
             ('recomputed_tokens', 'useful_progress_tokens', 'capacity_preemptions')}
    assert all(value >= 0 for value in delta.values())
    delta['covered_s'] = last['elapsed_s'] - first['elapsed_s']
    delta['recompute_over_useful'] = (delta['recomputed_tokens'] / delta['useful_progress_tokens']
                                     if delta['useful_progress_tokens'] else None)
    return delta


def avg(rows, key):
    def value(row):
        for part in key.split('.'):
            row = row[part]
        return row
    values = [value(row) for row in rows]
    return dict(mean=statistics.mean(values), minimum=min(values), maximum=max(values))


def analyze(root, plots):
    plan = json.loads((root / 'plan.json').read_text())
    suite = json.loads((root / 'suite.json').read_text())
    thresholds = dict(zip(suite['static_treatments'], suite['design']['static_thresholds'], strict=True))
    meta = suite['traces'][plan['profile']]['validation']
    source = Path(meta['path'])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == meta['sha256']
    trace = [json.loads(s) for s in source.read_text().splitlines()]
    measured = sorted((r for r in trace if not r['warmup']), key=lambda r: r['at_s'])
    cohorts = [measured[i * len(measured) // 4:(i + 1) * len(measured) // 4] for i in range(4)]
    paths = [(job['repeat'], method, root / job['repeat'] / method / (source.stem + '.json'))
             for job in plan['jobs'] for method in job['treatments']]
    reference = Path(plan['source_suite']).parent / 'repeat_01/fcfs' / (source.stem + '.json')
    paths.insert(0, ('historical', 'fcfs', reference))
    rows, datasets = [], {}
    for run, method, path in paths:
        row = analyze_run(path, trace, meta, method, run,
                          dict(static_threshold=thresholds.get(method)))
        data = json.loads(path.read_text())
        datasets[run, method] = data
        lookup = {r['request_id']: r for r in data['requests']}
        row['cohorts'] = []
        for i, cohort in enumerate(cohorts):
            rs = [lookup[r['request_id']] for r in cohort]
            lo = cohort[0]['at_s']
            hi = cohorts[i + 1][0]['at_s'] if i < 3 else measured[-1]['at_s']
            row['cohorts'].append(dict(
                index=i + 1, requests=len(rs), start_s=lo, last_arrival_s=cohort[-1]['at_s'],
                window_end_s=hi, ttft_le2=sum(ttft(r) <= 2 for r in rs),
                ttft=distribution([ttft(r) for r in rs]),
                sse_max_gap=distribution([r['sse_gap_max_s'] for r in rs]),
                resources=resource_window(data, lo, hi), counters=counter_window(data, lo, hi)))
        row['pressure_admission_deferrals'] = data['attribution']['pressure_admission_deferrals']
        row['same_arrival_window_yield_rps'] = row['ttft_le2'] / (measured[-1]['at_s'] - measured[0]['at_s'])
        row['result_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(row)
    aggregates = {}
    keys = ('goodput_rps', 'ttft_le2', 'ttft_le2_fraction', 'ttft.p50', 'ttft.p95', 'ttft.p99',
            'e2e.p95', 'e2e.p99', 'sse_max_gap.p95', 'sse_max_gap.p99', 'sse_max_gap.maximum',
            'sse_gap_gt1s_requests', 'sse_gap_gt2s_requests', 'recompute_over_useful',
            'recomputed_tokens', 'preemptions', 'completion_rps', 'makespan_s', 'drain_s',
            'arrivals.kv_cache_usage_mean', 'arrivals.waiting_requests_mean', 'arrivals.waiting_max',
            'arrivals.running_requests_mean',
            'pressure_admission_deferrals', 'dispatch_delay.p99', 'same_arrival_window_yield_rps')
    for method in dict.fromkeys(r['method'] for r in rows):
        rs = [r for r in rows if r['method'] == method]
        aggregates[method] = dict(runs=len(rs), historical=method == 'fcfs',
                                  metrics={key: avg(rs, key) for key in keys})
        aggregates[method]['cohorts'] = [dict(index=i + 1,
            ttft_le2=avg([r['cohorts'][i] for r in rs], 'ttft_le2'),
            p95_ttft=avg([r['cohorts'][i] for r in rs], 'ttft.p95')) for i in range(4)]
    pairs = []
    if {'static90', 'static99'} <= set(aggregates):
        for job in plan['jobs']:
            r90 = {r['request_id']: r for r in datasets[job['repeat'], 'static90']['requests'] if not r['warmup']}
            r99 = {r['request_id']: r for r in datasets[job['repeat'], 'static99']['requests'] if not r['warmup']}
            buckets = dict(both_pass=0, only90_pass=0, only99_pass=0, neither_pass=0)
            for request_id, r in r90.items():
                a, b = ttft(r) <= 2, ttft(r99[request_id]) <= 2
                key = 'both_pass' if a and b else 'only90_pass' if a else 'only99_pass' if b else 'neither_pass'
                buckets[key] += 1
            pairs.append(dict(run=job['repeat'], **buckets))
    report = dict(profile=plan['profile'], trace_sha256=meta['sha256'], rows=rows,
                  aggregates=aggregates, paired_requests=pairs,
                  configuration=dict(thresholds=thresholds, repeats=len(plan['jobs']), measured_requests=len(measured)),
                  trace_cohorts=[dict(index=i+1, requests=len(c),
                      prompt=distribution([r['prompt_tokens'] for r in c]),
                      output=distribution([r['output_tokens'] for r in c])) for i,c in enumerate(cohorts)],
                  definitions=dict(primary='TTFT <= 2 s pass count / measured makespan, including drain',
                      ttft='First nonempty SSE event minus planned arrival',
                      stall='Per-request maximum nonempty SSE gap; not verified token ITL',
                      recompute='R/U: repeated scheduled tokens / useful progress tokens, counter delta over measurement time',
                      repeats='Arithmetic mean of independent run metrics; min/max are observed ranges, not confidence intervals',
                      cohorts='Four equal request-count arrival cohorts, identical request IDs across methods'))
    output = root / 'analysis'
    output.mkdir(exist_ok=True)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    write_report(root, report, meta, plan)
    if plots:
        draw(output, report, datasets, cohorts)
    print(json.dumps(aggregates, indent=2))
    return report


def write_report(root, report, meta, plan):
    orders = '、'.join('→'.join(job['treatments']) for job in plan['jobs'])
    lines = ['# Azure scale 0.40：固定准入阈值对照', '',
        f"Trace：{meta['requests']} 个请求，前 {meta['requests'] - meta['measured_requests']} 个预热，"
        f"计量 {meta['measured_requests']} 个。最后到达时刻 {meta['last_arrival_s']:.3f} 秒。",
        f"固定阈值各运行 {len(plan['jobs'])} 次，顺序为 {orders}。FCFS 为上一轮同配置、同源码、同输入的历史参考。",
        '主指标为计划到达起算 TTFT≤2 秒的请求数 / 计量总时长（含排空）。生成停顿为每请求最大非空 SSE 间隔。',
        '下表为各轮指标的算术均值；括号为观察到的最小–最大值，不是置信区间。', '',
        '|方法|次数|Goodput req/s（范围）|TTFT≤2s %|TTFT p95 s|E2E p95 s|停顿 p99 s|R/U %|抢占|完成 req/s|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method, group in report['aggregates'].items():
        m = group['metrics']; g = m['goodput_rps']
        label = 'FCFS（历史）' if method == 'fcfs' else method
        lines.append(f"|{label}|{group['runs']}|{g['mean']:.4f} ({g['minimum']:.4f}–{g['maximum']:.4f})|"
                     f"{100*m['ttft_le2_fraction']['mean']:.2f}|{m['ttft.p95']['mean']:.3f}|"
                     f"{m['e2e.p95']['mean']:.3f}|{m['sse_max_gap.p99']['mean']:.3f}|"
                     f"{100*m['recompute_over_useful']['mean']:.2f}|{m['preemptions']['mean']:g}|"
                     f"{m['completion_rps']['mean']:.4f}|")
    a = report['aggregates']
    if {'static90', 'static99'} <= set(a):
        x, y = a['static90']['metrics'], a['static99']['metrics']
        delta = 100 * (x['goodput_rps']['mean'] / y['goodput_rps']['mean'] - 1)
        lines += ['', f"0.90 相对 0.99 的平均 goodput 变化：**{delta:+.2f}%**。"
                  f"平均达标请求数分别为 {x['ttft_le2']['mean']:g} 和 {y['ttft_le2']['mean']:g}。",
                  f"两者平均计量总时长分别为 {x['makespan_s']['mean']:.3f} 和 {y['makespan_s']['mean']:.3f} 秒。"]
    lines += ['', '## 每次运行', '',
        '|轮次|方法|Goodput|达标/总数|TTFT p50/p95/p99 s|停顿 p99/最大 s|停顿>1s请求数|重算 token|抢占|派发延迟 p99 s|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in report['rows']:
        lines.append(f"|{r['run']}|{r['method']}|{r['goodput_rps']:.4f}|{r['ttft_le2']}/{r['requests']}|"
            f"{r['ttft']['p50']:.3f}/{r['ttft']['p95']:.3f}/{r['ttft']['p99']:.3f}|"
            f"{r['sse_max_gap']['p99']:.3f}/{r['sse_max_gap']['maximum']:.3f}|{r['sse_gap_gt1s_requests']}|"
            f"{r['recomputed_tokens']:g}|{r['preemptions']:g}|{r['dispatch_delay']['p99']:.5f}|")
    lines += ['', '## 相同到达请求分组', '',
        '按计量请求到达顺序等分成四组，每组请求数相同、时间跨度不同。分组在所有方法间固定；所有组均展示。', '',
        '|轮次|方法|组|到达范围 s|达标/总数|TTFT p95 s|对应时段 KV 均值 %|WAITING 均值|时段 R/U %|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in report['rows']:
        for c in r['cohorts']:
            v = c['resources']
            lines.append(f"|{r['run']}|{r['method']}|Q{c['index']}|{c['start_s']:.2f}–{c['last_arrival_s']:.2f}|"
                f"{c['ttft_le2']}/{c['requests']}|{c['ttft']['p95']:.3f}|"
                f"{100*v['kv_cache_usage_mean']:.2f}|{v['waiting_requests_mean']:.2f}|"
                f"{100*c['counters']['recompute_over_useful']:.2f}|")
    lines += ['', '时段 R/U 取该到达分组对应时间区间内首尾采样的计数器差，不是该组请求自身的精确重算归属。']
    lines += ['', '## 逐请求配对', '',
        '|轮次|两者都达标|仅0.90达标|仅0.99达标|两者都未达标|', '|---|---:|---:|---:|---:|']
    for p in report['paired_requests']:
        lines.append(f"|{p['run']}|{p['both_pass']}|{p['only90_pass']}|{p['only99_pass']}|{p['neither_pass']}|")
    lines += ['', '## 资源状态与解释边界', '',
        '|轮次|方法|KV均值 %|KV≥95%时间 %|RUNNING均值|WAITING均值/最大|准入推迟累计次数|',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in report['rows']:
        v = r['arrivals']
        lines.append(f"|{r['run']}|{r['method']}|{100*v['kv_cache_usage_mean']:.2f}|"
            f"{100*v['kv_ge0.95_fraction']:.2f}|{v['running_requests_mean']:.2f}|"
            f"{v['waiting_requests_mean']:.2f}/{v['waiting_max']:g}|{r['pressure_admission_deferrals']:g}|")
    lines += ['',
        '资源均值取所有方法相同的计量首个到达至最后到达区间，按采样间隔加权。计数器的计量时间可能包含仍在执行的预热请求，不能解释为只属于计量请求的精确开销。',
        '静态准入判据为当前 KV 占用比例 + 本轮候选新增 token 数 / KV 容量 ≤ 阈值。'
        '它保持 WAITING 的 FCFS 顺序，对队首不放行时暂停准入；RUNNING 的后续生成仍会增长 KV，故阈值不是实际占用硬上限。',
        '抢占、重算与延迟的共同变化可支持机制解释；这些聚合指标不能将全部延迟差异精确归因于重算。'
        '本实验仅比较该固定 Trace 下两个阈值，不代表连续阈值空间的最优值，也不直接证明动态方法优于静态方法。', '',
        f"Trace SHA256：`{meta['sha256']}`。完整原始结果哈希见 completion_audit.json。", '',
        '## 复现', '', '在 alias 的 `/home/jacazjx/my_vllm` 下执行；已有完整结果会跳过。', '',
        '```bash', '.venv/bin/python benchmarks/lyraserve_tail/motivation/run_azure_thresholds.py \\',
        f"  --source-suite {plan['source_suite']} \\",
        f"  --profile {plan['profile']} --thresholds " + ' '.join(str(x) for x in report['configuration']['thresholds'].values()) +
        f" --repeats {len(plan['jobs'])} \\",
        f'  --root {root.as_posix()}', '```', '',
        '重新执行推理请使用新的 `--root`，避免复用已有结果。', '']
    (root / 'analysis/固定阈值对照.md').write_text('\n'.join(lines), encoding='utf-8')


def draw(output, report, datasets, cohorts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'fcfs': '#7b8493', 'static90': '#16856c', 'static99': '#bc6530'}
    methods = list(report['aggregates'])
    names = {'fcfs': 'FCFS (prior run)', 'static90': 'Fixed 0.90', 'static99': 'Fixed 0.99'}
    for i, method in enumerate(methods):
        colors.setdefault(method, plt.get_cmap('tab10')(i % 10))
        names.setdefault(method, 'Fixed ' + str(report['configuration']['thresholds'].get(method, method)))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for ax, key, title in zip(axes[0], ('goodput_rps', 'ttft.p95', 'recompute_over_useful'),
                              ('TTFT <= 2s goodput (req/s)', 'TTFT p95 (s)', 'Recomputed / useful tokens (%)')):
        factor = 100 if key == 'recompute_over_useful' else 1
        for i, method in enumerate(methods):
            s = report['aggregates'][method]['metrics'][key]
            y = factor * s['mean']
            ax.bar(i, y, color=colors[method], alpha=.85, width=.6)
            if report['aggregates'][method]['runs'] > 1:
                ax.errorbar(i, y, yerr=[[factor*(s['mean']-s['minimum'])],
                                      [factor*(s['maximum']-s['mean'])]], color='black', capsize=5)
            ax.annotate(f'{y:.2f}', (i, factor*s['maximum']), xytext=(0, 5),
                        textcoords='offset points', ha='center', va='bottom', fontsize=9)
        ax.set_xticks(range(len(methods)), [names[m] for m in methods], fontsize=9)
        ax.set_title(title)
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1]*1.15)
        ax.grid(axis='y', alpha=.2)
    for (run, method), data in datasets.items():
        values = sorted(ttft(r) for r in data['requests'] if not r['warmup'])
        style = '--' if run == 'repeat_02' else '-'
        axes[1, 0].plot(values, [(i+1)/len(values) for i in range(len(values))],
                        color=colors[method], linestyle=style, label=names[method]+' '+run)
        samples = data['z_timeseries']
        # Half-minute buckets show every measurement segment.
        buckets = {}
        for s in samples:
            absolute = s['elapsed_s'] + data['measurement_start_s']
            buckets.setdefault(int(absolute//30), []).append(s['waiting_requests'])
        axes[1, 2].plot([k*30+15 for k in sorted(buckets)],
                        [statistics.mean(buckets[k]) for k in sorted(buckets)],
                        color=colors[method], linestyle=style, alpha=.9)
    axes[1, 0].axvline(2, color='black', linestyle=':', linewidth=1)
    axes[1, 0].set(xscale='symlog', xlabel='TTFT from planned arrival (s)', ylabel='CDF',
                   title='TTFT distribution (solid: first; dashed: second)')
    axes[1, 0].legend(fontsize=7, loc='lower right')
    axes[1, 0].grid(alpha=.2)
    for method in methods:
        values = report['aggregates'][method]['cohorts']
        axes[1, 1].plot(range(1,5), [100*c['ttft_le2']['mean']/len(cohorts[i]) for i,c in enumerate(values)],
                        marker='o', color=colors[method], label=names[method])
    axes[1, 1].set(xticks=[1,2,3,4], xticklabels=['Q1','Q2','Q3','Q4'], ylim=(0,105),
                   ylabel='TTFT <= 2s (%)', title='Same arrival cohorts (equal request counts)')
    axes[1, 1].grid(alpha=.2)
    axes[1, 2].set(xlabel='Time from trace start (s)', ylabel='Waiting requests',
                   title='WAITING queue (30s sample means)')
    axes[1, 2].grid(alpha=.2)
    config = report['configuration']
    fig.suptitle(f"{report['profile']} | {config['measured_requests']:,} measured requests | "
                 f"Fixed thresholds: {config['repeats']} alternating-order repeats", fontsize=13)
    fig.supxlabel('Bars: run means; error bars: observed min-max range. Historical FCFS: one run.', fontsize=9)
    for extension in ('png', 'pdf'):
        fig.savefig(output / ('comparison.'+extension), dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('benchmark_results/4090/azure_s0p4_threshold_20260920'))
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    analyze(args.root, args.plots)
