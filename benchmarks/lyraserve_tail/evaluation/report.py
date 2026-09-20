"""Goodput, latency, arrival-cohort phase metrics and observed resource curves."""
import json
import math
import statistics
from collections import defaultdict

from common import (require, read_trace, analyze_run, distribution, window_metrics)


def phase_metrics(data, trace, phases, slo):
    by_id = {r['request_id']:r for r in data['requests']}
    result = []
    for phase in phases:
        cohort = [by_id[r['request_id']] for r in trace if not r['warmup'] and r['phase']==phase['name']]
        require(cohort, 'Empty measured phase: '+phase['name'])
        ttft = [r['ttft_s']+r['started_offset_s']-r['at_s'] for r in cohort]
        passed = sum(t <= slo for t in ttft)
        result.append(dict(phase, requests=len(cohort), ttft_pass_count=passed,
            ttft_pass_fraction=passed/len(cohort), ttft=distribution(ttft),
            e2e=distribution([r['finished_offset_s']-r['at_s'] for r in cohort]),
            sse_max_gap=distribution([r['sse_gap_max_s'] for r in cohort]),
            resources=window_metrics(data, phase['start_s'], phase['end_s'])))
    return result


def spread(values):
    return dict(mean=statistics.mean(values), minimum=min(values), maximum=max(values),
                stddev=statistics.stdev(values) if len(values)>1 else None)


def collect(output, group='all', methods=None, repeat=None, allow_partial=False):
    from experiment import check_frozen, select_jobs, job_folder, checked_result
    manifest = check_frozen(output)
    selected = select_jobs(manifest, group, methods, repeat)
    pending = 'selection_sha256' not in manifest
    require(allow_partial or not pending or group in ('azure','capacity'), 'Mixed selection is pending')
    slo = manifest['configuration']['replay']['ttft_slo_s']
    rows, missing = [], []
    for job in selected:
        path = job_folder(output, job)/'result.json'
        if not path.is_file():
            missing.append(str(path))
            continue
        data = checked_result(output, manifest, job)
        meta = manifest['traces'][job['profile']]
        trace = read_trace(meta['path'])
        row = analyze_run(path, trace, meta, job['method'], str(job['repeat']), {}, ttft_slo_s=slo)
        row.pop('static_threshold', None)
        row.pop('beta', None)
        row.update(job)
        row['phases'] = phase_metrics(data, trace, meta['phases'], slo)
        rows.append(row)
    require(allow_partial or not missing, f'{len(missing)} selected results missing; use --allow-partial for progress only')
    require(rows, 'No complete results to analyze')
    groups = defaultdict(list)
    for row in rows:
        groups[row['profile'],row['method']].append(row)
    aggregates = []
    for (profile,method), members in sorted(groups.items()):
        aggregate = dict(profile=profile, method=method, repetitions=len(members))
        for key in ('goodput_rps','completion_rps','ttft_pass_fraction','recompute_over_useful','preemptions'):
            aggregate[key] = spread([r[key] for r in members])
        for key,nested in (('ttft_p95',('ttft','p95')),('e2e_p95',('e2e','p95')),('gap_p99',('sse_max_gap','p99'))):
            aggregate[key] = spread([r[nested[0]][nested[1]] for r in members])
        aggregates.append(aggregate)
    exp = manifest['configuration']['experiment']
    planned_total = (2+len(manifest['configuration']['workloads']['mixed']['orders']))*exp['repetitions']*len(exp['methods'])
    return dict(ttft_slo_s=slo, selected_planned_runs=len(selected), completed_runs=len(rows),
                suite_planned_runs=planned_total, selected_complete=not missing and not (pending and group=='all'),
                full_suite_complete=not pending and not missing and group=='all' and not methods and repeat is None,
                mixed_selection_pending=pending, missing=missing, rows=rows, aggregates=aggregates,
                primary_metric='Requests meeting planned-arrival TTFT SLO / measured makespan including final drain',
                phase_metric='Arrival-phase cohorts retain their entire response, including cross-phase completions',
                stall_metric='Maximum nonempty SSE gap per request; not verified per-token ITL',
                oracle_note='oracle_rate_limited reserves lifetime KV using max_tokens, equal to output length under this forced-length replay; not a goodput upper bound')


def analyze(output, group='all', methods=None, repeat=None, allow_partial=False, plots=False):
    result = collect(output, group, methods, repeat, allow_partial)
    folder = output/'analysis'
    folder.mkdir(exist_ok=True)
    # Preserve reports for different subsets instead of silently overwriting them.
    label = group + ('_'+ '_'.join(methods) if methods else '') + (f'_repeat_{repeat:02d}' if repeat else '')
    (folder/f'{label}_summary.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    lines = ['# 三类 Trace 实验', '',
        f"本次选择完成 {result['completed_runs']}/{result['selected_planned_runs']}；完整实验计划 {result['suite_planned_runs']} 次。",
        f"完整实验完成：{result['full_suite_complete']}。混合 Trace 待选片：{result['mixed_selection_pending']}。", '',
        f"主指标：从计划到达起算 TTFT≤{result['ttft_slo_s']:g}s 的请求数 / 计量总时长，包含排空。",
        '下表是重复运行均值；范围为 min–max，不是置信区间。生成停顿是每请求最大非空 SSE 间隔。', '',
        '|Trace|方法|次数|Goodput req/s（范围）|达标率 %|TTFT p95 s|E2E p95 s|停顿 p99 s|R/U %|抢占|',
        '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in result['aggregates']:
        g = r['goodput_rps']
        lines.append(f"|{r['profile']}|{r['method']}|{r['repetitions']}|{g['mean']:.4f} ({g['minimum']:.4f}–{g['maximum']:.4f})|"
                     f"{100*r['ttft_pass_fraction']['mean']:.2f}|{r['ttft_p95']['mean']:.3f}|{r['e2e_p95']['mean']:.3f}|"
                     f"{r['gap_p99']['mean']:.3f}|{100*r['recompute_over_useful']['mean']:.2f}|{r['preemptions']['mean']:.1f}|")
    lines += ['', '## 按到达阶段统计', '',
              '跨阶段完成的请求归于其到达阶段。下面的达标率不是按阶段排空时间定义的 goodput。', '',
              '|Trace|方法|重复|阶段|请求数|达标率 %|TTFT p95 s|停顿 p99 s|',
              '|---|---|---:|---|---:|---:|---:|---:|']
    for row in result['rows']:
        for p in row['phases']:
            lines.append(f"|{row['profile']}|{row['method']}|{row['repeat']}|{p['name']}|{p['requests']}|"
                         f"{100*p['ttft_pass_fraction']:.2f}|{p['ttft']['p95']:.3f}|{p['sse_max_gap']['p99']:.3f}|")
    lines += ['', 'oracle_rate_limited 使用完整长度对应的 KV 预留，不是 goodput 严格上界。',
              'R/U 是实际重算调度 token / 有效进度 token；不搜索最佳比例或最佳固定阈值。',
              '服务端计数器可能包含仍在执行的预热请求；时间窗资源统计与到达阶段请求统计分开解释。', '']
    (folder/f'{label}_report.md').write_text('\n'.join(lines), encoding='utf-8')
    if plots:
        draw(output, folder, label, result)
    print(json.dumps({k:result[k] for k in ('completed_runs','selected_planned_runs','full_suite_complete')}))
    return result


def draw(output, folder, label, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from experiment import manifest_for
    from common import load_json
    manifest = manifest_for(output)
    methods = manifest['configuration']['experiment']['methods']
    profiles = sorted({r['profile'] for r in result['aggregates']})
    fig, axes = plt.subplots(1, len(profiles), figsize=(5*len(profiles),4.5), squeeze=False, constrained_layout=True)
    for ax,profile in zip(axes[0],profiles):
        found = {r['method']:r for r in result['aggregates'] if r['profile']==profile}
        names = [m for m in methods if m in found]
        for i,name in enumerate(names):
            g = found[name]['goodput_rps']
            ax.bar(i,g['mean'],color=plt.get_cmap('tab10')(methods.index(name)))
            ax.errorbar(i,g['mean'],yerr=[[g['mean']-g['minimum']],[g['maximum']-g['mean']]],color='black',capsize=3)
        ax.set(title=profile, ylabel='TTFT goodput (req/s)', xticks=range(len(names)), xticklabels=names)
        ax.tick_params(axis='x',labelrotation=40)
    fig.suptitle(f"{'Complete' if result['full_suite_complete'] else 'Subset / partial'} | TTFT <= {result['ttft_slo_s']:g}s | min-max error bars")
    for ext in ('png','pdf'):
        fig.savefig(folder/f'{label}_goodput.{ext}',dpi=160)
    plt.close(fig)
    grouped = defaultdict(list)
    for row in result['rows']:
        grouped[row['profile'],row['repeat']].append(row)
    for (profile,repeat), members in grouped.items():
        fig, axes = plt.subplots(6,1,figsize=(12,13),sharex=True,constrained_layout=True)
        meta = manifest['traces'][profile]
        origin = meta['measurement_start_s']
        for row in members:
            data = load_json(row['result'])
            samples = data['z_timeseries']
            times = [s['elapsed_s'] for s in samples]
            color = plt.get_cmap('tab10')(methods.index(row['method']))
            keys = ['kv_cache_usage','waiting_requests','admission_threshold','preemptions','recomputed_tokens']
            for ax,key in zip(axes,keys):
                initial = samples[0][key] if key in ('preemptions','recomputed_tokens') else 0
                ax.plot(times,[s[key]-initial for s in samples],label=row['method'],color=color,lw=1)
                ax.set_ylabel(key.replace('_',' '))
            bins = defaultdict(list)
            for r in data['requests']:
                if not r['warmup']:
                    bins[math.floor((r['at_s']-origin)/10)].append(r['ttft_s']+r['started_offset_s']-r['at_s'])
            axes[-1].plot([b*10+5 for b in sorted(bins)], [distribution(bins[b])['p95'] for b in sorted(bins)],color=color)
        for ax in axes:
            for phase in meta['phases'][1:]:
                ax.axvline(phase['start_s']-origin,color='gray',ls=':',lw=.8)
            ax.grid(alpha=.2)
        if meta['group']=='mixed':
            for phase in meta['phases']:
                axes[0].text((phase['start_s']+phase['end_s'])/2-origin,1.01,phase['kind'],
                             transform=axes[0].get_xaxis_transform(),ha='center',fontsize=8)
        axes[-1].axhline(result['ttft_slo_s'],ls='--',color='black',lw=.8)
        axes[-1].set(ylabel='Arrival-bin TTFT p95 (s)',xlabel='Seconds since first measured arrival; 10s arrival bins')
        axes[0].legend(ncol=3,fontsize=8)
        fig.suptitle(f'{profile} / repetition {repeat} | observed control and transition behavior')
        fig.savefig(folder/f'{label}_{profile}_repeat_{repeat:02d}_timeline.png',dpi=140)
        plt.close(fig)
