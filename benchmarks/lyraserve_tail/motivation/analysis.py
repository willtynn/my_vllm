"""Generate metrics and figures from new runs or hash-verified retained reference runs."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

from runtime.checks import read_trace, sha, validate_result
from runtime.metrics import analyze_run


def collect(output, allow_partial=False, reference_index=None):
    from experiment import load_manifest, planned_results
    if reference_index:
        index = json.loads(reference_index.read_text(encoding='utf-8'))
        slo = index['ttft_slo_s']
        records = index['records']
        for r in records:
            assert sha(r['result']) == r['result_sha256'], r['result']
            assert sha(r['execution']) == r['execution_sha256'], r['execution']
        origin = 'Retained historical runs; no inference executed during analysis'
    else:
        manifest = load_manifest(output)
        slo = manifest['configuration']['replay']['ttft_slo_s']
        records = [dict(group=job['group'], repeat=job['repeat'], profile=profile, method=method,
                        result=path.as_posix(), metadata=manifest['traces'][profile],
                        parameters=manifest['parameters'][method])
                   for job, profile, method, path in planned_results(output, manifest)]
        origin = 'Runs from the frozen experiment manifest'
    rows, missing = [], []
    for record in records:
        path, meta = Path(record['result']), record['metadata']
        if not path.is_file():
            missing.append(path.as_posix())
            continue
        assert sha(meta['path']) == meta['sha256'], meta['path']
        trace = read_trace(meta['path'])
        data = validate_result(path, trace)
        if record['method'] == 'fcfs':
            assert data['attribution']['pressure_admission_deferrals'] == 0
        row = analyze_run(path, trace, meta, record['method'], f"repeat_{record['repeat']:02d}",
                          record['parameters'], ttft_slo_s=slo)
        row.update(group=record['group'], profile=record['profile'], scale=meta.get('scale'),
                    repeat=record['repeat'], result_sha256=sha(path))
        rows.append(row)
    if missing and not allow_partial:
        raise ValueError(f'{len(missing)} planned results missing; use --allow-partial only for progress inspection')
    assert rows, 'No completed results to analyze'
    groups = defaultdict(list)
    for row in rows:
        groups[row['group'], row['profile'], row['method']].append(row)
    aggregates = []
    for (group, profile, method), members in sorted(groups.items()):
        result = dict(group=group, profile=profile, method=method, repeats=len(members),
                      scale=members[0]['scale'], static_threshold=members[0]['static_threshold'])
        for key in ('goodput_rps', 'completion_rps', 'ttft_pass_fraction', 'recompute_over_useful',
                    'preemptions', 'makespan_s', 'ttft_p95', 'e2e_p95', 'gap_p99'):
            nested = dict(ttft_p95=('ttft', 'p95'), e2e_p95=('e2e', 'p95'), gap_p99=('sse_max_gap', 'p99'))
            values = ([r[nested[key][0]][nested[key][1]] for r in members] if key in nested
                      else [r[key] for r in members])
            result[key] = dict(mean=statistics.mean(values), minimum=min(values), maximum=max(values))
        aggregates.append(result)
    return dict(origin=origin, ttft_slo_s=slo, complete=not missing,
                planned_runs=len(records), completed_runs=len(rows), missing=missing,
                primary_metric='count(planned-arrival TTFT <= SLO) / measured makespan including drain',
                stall_metric='Per-request maximum nonempty SSE gap, not verified token ITL',
                recompute_metric='Observed repeated scheduled tokens / useful progress tokens (time-window counters)',
                rows=rows, aggregates=aggregates)


def analyze(output, plots=False, allow_partial=False, reference_index=None):
    report = collect(output, allow_partial, reference_index)
    folder = output / 'analysis'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    text = ['# Motivation 实验结果', '',
            f"{report['origin']}。完成 {report['completed_runs']}/{report['planned_runs']} 次运行。", '',
            f"主指标：计划到达起算 TTFT≤{report['ttft_slo_s']:g} 秒的 goodput；分母包含排空。",
            '下表为各轮指标的算术均值，范围为最小–最大值，不是置信区间。生成间隔为非空 SSE 事件间隔。', '',
            '|组|Trace|方法|次数|Goodput req/s（范围）|达标率 %|TTFT p95 s|E2E p95 s|生成间隔 p99 s|R/U %|抢占|完成 req/s|',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in report['aggregates']:
        g = r['goodput_rps']
        text.append(f"|{r['group']}|{r['profile']}|{r['method']}|{r['repeats']}|"
            f"{g['mean']:.4f} ({g['minimum']:.4f}–{g['maximum']:.4f})|"
            f"{100*r['ttft_pass_fraction']['mean']:.2f}|{r['ttft_p95']['mean']:.3f}|"
            f"{r['e2e_p95']['mean']:.3f}|{r['gap_p99']['mean']:.3f}|"
            f"{100*r['recompute_over_useful']['mean']:.2f}|{r['preemptions']['mean']:g}|{r['completion_rps']['mean']:.4f}|")
    text += ['', '## 每次运行', '',
             '|组|Trace|轮次|方法|达标/计量请求|Goodput req/s|TTFT p95 s|重算 token|抢占|',
             '|---|---|---:|---|---:|---:|---:|---:|---:|']
    for r in report['rows']:
        text.append(f"|{r['group']}|{r['profile']}|{r['repeat']}|{r['method']}|"
            f"{r['ttft_pass_count']}/{r['requests']}|{r['goodput_rps']:.4f}|{r['ttft']['p95']:.3f}|"
            f"{r['recomputed_tokens']:.0f}|{r['preemptions']:.0f}|")
    text += ['', '服务端计数器按计量时间取差，可能包含仍在执行的预热请求。不同 Trace 下的阈值排序反转支持自适应的动机，'
             '但不能单独证明动态方法更好，也没有确定连续参数空间的最优阈值。', '']
    (folder / 'report.md').write_text('\n'.join(text), encoding='utf-8')
    if plots:
        draw(folder, report)
    print(json.dumps(dict(completed=report['completed_runs'], planned=report['planned_runs'],
                         complete=report['complete'], report=str(folder / 'report.md'))))
    return report


def draw(folder, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = report['aggregates']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    native = sorted((r for r in rows if r['group'] == 'load_scan'), key=lambda r: r['scale'])
    if native:
        x = [r['scale'] for r in native]
        axes[0].plot(x, [r['goodput_rps']['mean'] for r in native], 'o-', color='#16856c', label='TTFT goodput')
        axes[0].set(xlabel='Azure arrival scale', ylabel='Goodput (req/s)', title='Native FCFS under increasing load')
        twin = axes[0].twinx()
        twin.plot(x, [100*r['recompute_over_useful']['mean'] for r in native], 's--', color='#bc6530', label='Recomputed / useful')
        twin.set_ylabel('Recomputed / useful tokens (%)')
        handles = axes[0].get_lines() + twin.get_lines()
        axes[0].legend(handles, [line.get_label() for line in handles], loc='center left', fontsize=9)
        axes[0].grid(alpha=.2)
    else:
        axes[0].text(.5, .5, 'Load scan not run', ha='center', transform=axes[0].transAxes)
    compare = [r for r in rows if r['group'] == 'threshold_compare' and r['static_threshold'] is not None]
    profiles = sorted({r['profile'] for r in compare})
    methods = sorted({r['method'] for r in compare}, key=lambda m: next(r['static_threshold'] for r in compare if r['method']==m))
    if compare:
        width = .8 / len(methods)
        for i, method in enumerate(methods):
            for j, profile in enumerate(profiles):
                found = [r for r in compare if r['profile'] == profile and r['method'] == method]
                if not found:
                    continue
                r = found[0]; g = r['goodput_rps']
                best = max(v['goodput_rps']['mean'] for v in compare if v['profile'] == profile)
                x = j - .4 + width*(i+.5)
                axes[1].bar(x, g['mean']/best, width=width, color=plt.get_cmap('tab10')(i),
                            label=f"Fixed {r['static_threshold']:g}" if j==0 else None)
                axes[1].errorbar(x, g['mean']/best,
                    yerr=[[(g['mean']-g['minimum'])/best], [(g['maximum']-g['mean'])/best]], color='black', capsize=3)
        axes[1].set(xticks=range(len(profiles)), xticklabels=profiles, ylim=(0,1.15),
                    ylabel='Goodput / best tested fixed-threshold mean', title='Threshold preference across traces')
        axes[1].legend(); axes[1].grid(axis='y', alpha=.2)
    else:
        axes[1].text(.5, .5, 'Threshold comparison not run', ha='center', transform=axes[1].transAxes)
    status = 'Complete' if report['complete'] else 'PARTIAL'
    fig.suptitle(f"{status}: {report['completed_runs']}/{report['planned_runs']} runs | TTFT SLO {report['ttft_slo_s']:g}s")
    fig.supxlabel('Error bars: observed min-max range, not confidence intervals.', fontsize=9)
    for extension in ('png', 'pdf'):
        fig.savefig(folder / ('motivation.' + extension), dpi=180)
    plt.close(fig)
