"""Audit motivation runs, summarize every tested point, and draw exportable figures."""
import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kv_threshold_sweep'))
from analyze_suite import analyze_run


def common_burst_window(path, meta, horizon=192.0):
    """Common prefix: LCM(32,48,64)=192 s, 1642 identical P/O pairs."""
    if 'active_periods' not in meta.get('profile', {}):
        return None
    data = json.loads(path.read_text())
    origin = meta['measurement_start_s']
    requests = [r for r in data['requests'] if not r['warmup'] and r['at_s'] < origin+horizon]
    # This supplement is valid only for the frozen 1960-request profiles.
    if len(requests) != 1642 or max(r['at_s'] for r in data['requests']) < origin+horizon:
        return None
    samples = data['z_timeseries']
    before = [s for s in samples if s['elapsed_s']+data['measurement_start_s'] < origin+horizon]
    tail = [s for s in before if s['elapsed_s']+data['measurement_start_s'] >= origin+horizon-1]
    first, last = before[0], before[-1]
    useful = last['useful_progress_tokens']-first['useful_progress_tokens']
    recomputed = last['recomputed_tokens']-first['recomputed_tokens']
    return dict(horizon_s=horizon, requests=len(requests),
        ttft_le2=sum(r['ttft_s']+r['started_offset_s']-r['at_s']<=2 for r in requests),
        goodput_rps=sum(r['ttft_s']+r['started_offset_s']-r['at_s']<=2 for r in requests)/horizon,
        idle_last_second=bool(tail) and all(s['running_requests']==0 and s['waiting_requests']==0
                                           and s['kv_cache_usage']==0 for s in tail),
        all_cohort_requests_finished=all(r['finished_offset_s']<origin+horizon for r in requests),
        counter_start_s=first['elapsed_s'], counter_end_s=last['elapsed_s'],
        sampled_recompute_over_useful=recomputed/useful if useful else None,
        sampled_recomputed_tokens=recomputed, sampled_useful_tokens=useful)


def recovery_audit(path, meta):
    profile = meta.get('profile', {})
    if 'active_periods' not in profile:
        return None
    data = json.loads(path.read_text())
    active, period = profile['active_periods'], profile['period_s']
    cycle = (active + profile['idle_periods']) * period
    origin = meta['measurement_start_s']
    measured = [r for r in data['requests'] if not r['warmup']]
    groups = defaultdict(list)
    for r in measured:
        groups[int((r['at_s'] - origin) / cycle)].append(r)
    rows = []
    for index, requests in sorted(groups.items()):
        boundary = origin + (index + 1) * cycle
        samples = [s for s in data['z_timeseries']
                   if boundary - 1 <= s['elapsed_s'] + data['measurement_start_s'] < boundary]
        complete = index < max(groups)
        rows.append(dict(index=index, requests=len(requests), complete_train=complete,
            ttft_le2=sum(r['ttft_s'] + r['started_offset_s'] - r['at_s'] <= 2 for r in requests),
            recovery_samples=len(samples),
            idle_entire_last_second=(bool(samples) and all(
                s['running_requests'] == 0 and s['waiting_requests'] == 0 and s['kv_cache_usage'] == 0
                for s in samples)) if complete else None))
    return rows


def collect(root):
    plan = json.loads((root/'plan.json').read_text())
    planned = len(plan['azure']['scales']) + sum(len(v) for stage in ('synthetic_methods','repeat_methods')
                                              for v in plan[stage].values())
    supplement=root/'supplement_plan.json'
    if supplement.exists():planned+=sum(len(v) for v in json.loads(supplement.read_text())['methods'].values())
    rows = []
    expected, completed = [], []
    for part in ('azure', 'synthetic', 'supplement'):
        if not (root/part/'suite.json').exists():continue
        suite = json.loads((root / part / 'suite.json').read_text())
        parameters = {name: {'static_threshold': value} for name, value in
                      zip(suite['static_treatments'], suite['design']['static_thresholds'], strict=True)}
        for execution in (root / part).rglob('execution.json'):
            spec = json.loads(execution.read_text())
            for source in spec['traces']:
                for method in spec['treatments']:
                    expected.append(str((execution.parent / method / (Path(source).stem + '.json')).as_posix()))
        for profile, stages in suite['traces'].items():
            meta = stages['validation']
            trace_path = Path(meta['path'])
            assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == meta['sha256']
            trace = [json.loads(s) for s in trace_path.read_text().splitlines()]
            for path in sorted((root / part).rglob(trace_path.stem + '.json')):
                method = path.parent.name
                if method not in parameters and method != 'fcfs':
                    continue
                run = path.relative_to(root / part).parts[0]
                row = analyze_run(path, trace, meta, method, run, parameters.get(method, {}))
                if method == 'fcfs':
                    # The exported threshold gauge has a default value even when
                    # FCFS admission ignores it. Deferrals must remain zero.
                    data = json.loads(path.read_text())
                    assert data['attribution']['pressure_admission_deferrals'] == 0
                row.update(part=part, profile=profile, scale=meta.get('scale'),
                           offered_rps=meta.get('offered_rps'), recovery=recovery_audit(path, meta),
                           common_window=common_burst_window(path,meta))
                if row['recovery']:
                    complete = [c for c in row['recovery'] if c['complete_train']]
                    p = meta['profile']
                    period = p['period_s'] * (p['active_periods'] + p['idle_periods'])
                    row['complete_cycle_goodput'] = (sum(c['ttft_le2'] for c in complete) / (len(complete)*period)) if complete else None
                    row['complete_cycle_count'] = len(complete)
                    row['complete_cycle_all_drained'] = all(c['idle_entire_last_second'] for c in complete)
                rows.append(row)
                completed.append(path.as_posix())
    assert set(completed) <= set(expected), 'Unregistered result found'
    groups = defaultdict(list)
    for row in rows:
        groups[(row['part'], row['profile'], row['method'])].append(row)
    aggregates = []
    for (part, profile, method), values in sorted(groups.items()):
        result = dict(part=part, profile=profile, method=method, n=len(values),
                      scale=values[0]['scale'], static_threshold=values[0]['static_threshold'])
        for key in ('goodput_rps', 'completion_rps', 'ttft_le2_fraction', 'recompute_over_useful',
                    'recomputed_tokens', 'preemptions', 'drain_s'):
            series = [r[key] for r in values]
            result[key] = dict(mean=statistics.mean(series), minimum=min(series), maximum=max(series))
        for key in ('ttft', 'e2e', 'sse_max_gap'):
            series = [r[key]['p95' if key != 'sse_max_gap' else 'p99'] for r in values]
            result[key] = dict(mean=statistics.mean(series), minimum=min(series), maximum=max(series))
        if all(r.get('complete_cycle_goodput') is not None for r in values):
            series = [r['complete_cycle_goodput'] for r in values]
            result['complete_cycle_goodput'] = dict(mean=statistics.mean(series),minimum=min(series),maximum=max(series))
        aggregates.append(result)
    contrasts = []
    for profile in sorted({r['profile'] for r in rows if r['part'] != 'azure'}):
        selected = {r['method']: r for r in aggregates if r['profile'] == profile}
        static = [r for r in selected.values() if r['static_threshold'] is not None]
        best = max(static, key=lambda r: r['goodput_rps']['mean']) if static else None
        contrasts.append(dict(profile=profile, best_tested_static=best['method'] if best else None,
            gain90_over99=(selected['static90']['goodput_rps']['mean'] / selected['static99']['goodput_rps']['mean'] - 1)
                if {'static90', 'static99'} <= selected.keys() else None))
    shared = None
    primary = ['capacity_knee', 'burst_train_1p5x']
    fixed = {profile: {r['method']:r for r in aggregates if r['profile']==profile
                      and r['static_threshold'] is not None} for profile in primary}
    if all(set(suite['static_treatments']) <= fixed[p].keys() for p in primary):
        best = {p:max(r['goodput_rps']['mean'] for r in fixed[p].values()) for p in primary}
        candidates = []
        for method in suite['static_treatments']:
            losses = {p:1-fixed[p][method]['goodput_rps']['mean']/best[p] for p in primary}
            candidates.append(dict(method=method, loss_by_trace=losses, worst_loss=max(losses.values())))
        shared = dict(best_observed_fixed_goodput=best, candidates=candidates,
                      minimax_tested_fixed=min(candidates,key=lambda r:r['worst_loss']))
    reference=None
    primary=['capacity_knee','burst_train']
    fixed={p:{r['method']:r for r in aggregates if r['profile']==p and r['static_threshold'] is not None} for p in primary}
    if all(set(suite['static_treatments']) <= fixed[p].keys() for p in primary):
        best={p:max(r['goodput_rps']['mean'] for r in fixed[p].values()) for p in primary}
        candidates=[]
        for method in suite['static_treatments']:
            losses={p:1-fixed[p][method]['goodput_rps']['mean']/best[p] for p in primary}
            candidates.append(dict(method=method,loss_by_trace=losses,worst_loss=max(losses.values())))
        reference=dict(best_observed_fixed_goodput=best,candidates=candidates,
                       minimax_tested_fixed=min(candidates,key=lambda r:r['worst_loss']))
    return dict(rows=rows, aggregates=aggregates, contrasts=contrasts, shared_threshold_tradeoff=shared,
                reference_shared_threshold_tradeoff=reference,
                planned_results=planned,
                registered_results=len(expected), completed_results=len(completed),
                missing_registered_results=sorted(set(expected) - set(completed)))


def write_report(root, summary):
    output = root / 'analysis'
    output.mkdir(exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    text = ['# Motivation 实验数据', '',
        '主指标：计划到达起算 TTFT≤2 秒的达标数 / 测量 makespan（包含排空）。',
        'R/U 为实际重复调度 token / 新的有效进度；不把失效 KV 量或控制器 β 当作实际重算比。',
        '停顿为每请求最大非空 SSE 事件间隔，不等同于已验证的 token ITL。',
        '均值和范围来自同配置的运行级统计量；范围不是置信区间。各次回放见运行列，聚合次数见 summary.json 的 n。', '',
        f"当前已有 {summary['completed_results']}/{summary['planned_results']} 份计划结果。已注册但缺失：{len(summary['missing_registered_results'])}。",
        '已注册项只统计已启动的 execution；最终还需完整计划审计。', '',
        '|Trace|运行|方法|goodput|TTFT达标率|TTFT p95(s)|完成/s|R/U(%)|实际重算token|抢占|停顿p99(s)|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(summary['rows'], key=lambda r: (r['part'], r['profile'], r['run'], r['method'])):
        text.append(f"|{r['profile']}|{r['run']}|{r['method']}|{r['goodput_rps']:.4f}|"
                    f"{100*r['ttft_le2_fraction']:.2f}%|{r['ttft']['p95']:.3f}|{r['completion_rps']:.4f}|"
                    f"{100*r['recompute_over_useful']:.3f}|{r['recomputed_tokens']:.0f}|"
                    f"{r['preemptions']:.0f}|{r['sse_max_gap']['p99']:.3f}|")
    text += ['', '## 两个阈值的对照', '']
    for c in summary['contrasts']:
        text.append(f"- {c['profile']}: 已测固定阈值的最好均值来自 {c['best_tested_static']}；"
                    + (f"0.90 对 0.99 的 goodput 相对变化 {100*c['gain90_over99']:+.2f}%。"
                       if c['gain90_over99'] is not None else '配对尚未完成。'))
    if summary['shared_threshold_tradeoff']:
        shared=summary['shared_threshold_tradeoff']
        text += ['', '## 共用一个固定阈值的代价', '',
            '每种 Trace 以已测固定阈值中的最好 goodput 均值归一化；以下不是连续阈值空间的最优性证明。',
            '|阈值|capacity_knee 损失|burst_train_1p5x 损失|最坏损失|', '|---|---:|---:|---:|']
        for c in shared['candidates']:
            losses=c['loss_by_trace']
            text.append(f"|{c['method']}|{100*losses['capacity_knee']:.2f}%|{100*losses['burst_train_1p5x']:.2f}%|{100*c['worst_loss']:.2f}%|")
    if summary['reference_shared_threshold_tradeoff']:
        text += ['', '## 原始 burst_train 与 capacity_knee 的固定阈值折中', '',
            '|阈值|capacity_knee 损失|原始 burst_train 损失|最坏损失|', '|---|---:|---:|---:|']
        for c in summary['reference_shared_threshold_tradeoff']['candidates']:
            losses=c['loss_by_trace']
            text.append(f"|{c['method']}|{100*losses['capacity_knee']:.2f}%|{100*losses['burst_train']:.2f}%|{100*c['worst_loss']:.2f}%|")
    text += ['', '## 恢复间隔核查', '',
        '检查每个非末尾 train 之后、下一 train 到达前的最后一秒；所有采样均需 KV/RUNNING/WAITING=0。', '']
    for r in summary['rows']:
        if r['recovery']:
            checked = [c for c in r['recovery'] if c['complete_train']]
            text.append(f"- {r['profile']} / {r['run']} / {r['method']}: "
                        f"{sum(c['idle_entire_last_second'] for c in checked)}/{len(checked)} 恢复间隔完全空闲；"
                        f"各完整 train 的达标数 {[c['ttft_le2'] for c in checked]}；"
                        f"完整周期 goodput={r['complete_cycle_goodput']} req/s。")
    text += ['', '## 对齐的 192 秒 / 1642 请求窗口', '',
        '192 秒是原始、1.5x、2x 三种 train 周期的最小公倍数；窗口内请求长度序列相同。',
        'goodput 按该窗口的到达请求计数。另核查这些请求是否在窗口结束前完成，以及最后一秒是否排空。',
        'R/U 取窗口内首末 Prometheus 样本之差，覆盖范围略小于 192 秒；准确采样起止时间保留在 JSON。', '']
    for r in summary['rows']:
        w = r['common_window']
        if w:
            text.append(f"- {r['profile']} / {r['run']} / {r['method']}: {w['ttft_le2']}/1642 达标，"
                        f"goodput={w['goodput_rps']:.4f}，采样 R/U={100*w['sampled_recompute_over_useful']:.3f}%，"
                        f"全部完成={w['all_cohort_requests_finished']}，末秒空闲={w['idle_last_second']}。")
    (output / 'metrics.md').write_text('\n'.join(text) + '\n', encoding='utf-8')


def draw(root, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    output = root / 'analysis'
    rows = summary['aggregates']
    azure = sorted([r for r in rows if r['part'] == 'azure'], key=lambda r: r['scale'])
    if azure:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), constrained_layout=True)
        for ax, key, label, factor in zip(axes,
                ('goodput_rps', 'ttft', 'recompute_over_useful'),
                ('TTFT <= 2 s goodput (req/s)', 'p95 TTFT (s)', 'Recomputed / useful tokens (%)'), (1, 1, 100)):
            ax.plot([r['scale'] for r in azure], [factor*r[key]['mean'] for r in azure], 'o-', color='#2563a6')
            ax.set(xlabel='Arrival-rate scale', ylabel=label)
            ax.grid(alpha=.2)
            ax.set_ylim(bottom=0)
        for ext in ('png', 'pdf'): fig.savefig(output / f'fcfs_load.{ext}', dpi=200)
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), constrained_layout=True)
        for ax, key, label, factor in zip(axes,
                ('ttft_le2_fraction', 'completion_rps', 'sse_max_gap'),
                ('TTFT <= 2 s requests (%)', 'Completed requests / s', 'p99 request-max SSE gap (s)'), (100, 1, 1)):
            ax.plot([r['scale'] for r in azure], [factor*r[key]['mean'] for r in azure], 'o-')
            ax.set(xlabel='Arrival-rate scale', ylabel=label)
            ax.set_ylim(bottom=0); ax.grid(alpha=.2)
        for ext in ('png', 'pdf'): fig.savefig(output / f'fcfs_load_supplement.{ext}', dpi=200)
        plt.close(fig)
    profiles = ['capacity_knee', 'burst_train_1p5x']
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), constrained_layout=True)
    for col, profile in enumerate(profiles):
        observations = [r for r in rows if r['profile'] == profile]
        static = sorted([r for r in observations if r['static_threshold'] is not None], key=lambda r: r['static_threshold'])
        fcfs = next((r for r in observations if r['method'] == 'fcfs'), None)
        for ax, key, label, factor in zip(axes[:, col],
                ('goodput_rps', 'recompute_over_useful', 'sse_max_gap'),
                ('TTFT <= 2 s goodput (req/s)', 'Recomputed / useful tokens (%)', 'p99 request-max SSE gap (s)'), (1, 100, 1)):
            xs = [r['static_threshold'] for r in static]
            ys = [factor*r[key]['mean'] for r in static]
            errors = [[factor*(r[key]['mean']-r[key]['minimum']) for r in static],
                      [factor*(r[key]['maximum']-r[key]['mean']) for r in static]]
            ax.errorbar(xs, ys, yerr=errors, fmt='o-', capsize=3, label='Fixed threshold')
            if fcfs: ax.axhline(factor*fcfs[key]['mean'], ls='--', color='#bb5136', label='Native FCFS')
            ax.set(ylabel=label, xticks=[.8,.9,.95,.99], xlabel='Admission threshold')
            ax.set_ylim(bottom=0); ax.grid(alpha=.2)
        axes[0, col].set_title(profile)
        axes[0, col].legend(fontsize=8)
    for ext in ('png','pdf'): fig.savefig(output / f'threshold_tradeoff.{ext}', dpi=200)
    plt.close(fig)
    reference_profiles=['capacity_knee','burst_train']
    if any(r['profile']=='burst_train' for r in rows):
        fig,axes=plt.subplots(3,2,figsize=(10,9),constrained_layout=True)
        for col,profile in enumerate(reference_profiles):
            observations=[r for r in rows if r['profile']==profile]
            static=sorted([r for r in observations if r['static_threshold'] is not None],key=lambda r:r['static_threshold'])
            fcfs=next((r for r in observations if r['method']=='fcfs'),None)
            for ax,key,factor,label in zip(axes[:,col],('goodput_rps','recompute_over_useful','sse_max_gap'),
                    (1,100,1),('TTFT <= 2 s goodput (req/s)','Recomputed / useful tokens (%)','p99 request-max SSE gap (s)')):
                ax.errorbar([r['static_threshold'] for r in static],[factor*r[key]['mean'] for r in static],
                    yerr=[[factor*(r[key]['mean']-r[key]['minimum']) for r in static],
                          [factor*(r[key]['maximum']-r[key]['mean']) for r in static]],fmt='o-',capsize=3,label='Fixed threshold')
                if fcfs:ax.axhline(factor*fcfs[key]['mean'],ls='--',color='#bb5136',label='Native FCFS')
                ax.set(xlabel='Admission threshold',ylabel=label,xticks=[.8,.9,.95,.99]);ax.set_ylim(bottom=0);ax.grid(alpha=.2)
            axes[0,col].set_title(profile);axes[0,col].legend(fontsize=8)
        for ext in ('png','pdf'):fig.savefig(output/f'reference_threshold_tradeoff.{ext}',dpi=200)
        plt.close(fig)
    if summary['reference_shared_threshold_tradeoff']:
        fig,ax=plt.subplots(figsize=(6,3.6),constrained_layout=True)
        for profile in reference_profiles:
            candidates=summary['reference_shared_threshold_tradeoff']['candidates']
            ax.plot([int(c['method'][6:])/100 for c in candidates],
                    [100*c['loss_by_trace'][profile] for c in candidates],'o-',label=profile)
        ax.set(xlabel='Shared fixed threshold',ylabel='Goodput loss (%)',xticks=[.8,.9,.95,.99])
        ax.set_title("Relative to each trace's best tested fixed threshold",fontsize=9)
        ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend()
        for ext in ('png','pdf'):fig.savefig(output/f'reference_shared_regret.{ext}',dpi=200)
        plt.close(fig)
        if azure:
            fig,axes=plt.subplots(1,2,figsize=(9,3.2),constrained_layout=True)
            ax=axes[0];other=ax.twinx()
            good=ax.plot([r['scale'] for r in azure],[r['goodput_rps']['mean'] for r in azure],
                         'o-',color='#2563a6',label='TTFT goodput')
            repeated=other.plot([r['scale'] for r in azure],[100*r['recompute_over_useful']['mean'] for r in azure],
                               's--',color='#b35425',label='Recomputed / useful')
            ax.set(xlabel='Arrival-rate scale',ylabel='TTFT <= 2 s goodput (req/s)',title='Native FCFS under rising load')
            other.set_ylabel('Recomputed / useful tokens (%)',color='#b35425')
            ax.set_ylim(bottom=0);other.set_ylim(bottom=0);ax.grid(alpha=.2)
            ax.legend(good+repeated,[line.get_label() for line in good+repeated],fontsize=8,loc='center left')
            ax=axes[1]
            for profile,style in zip(reference_profiles,('o-','s--')):
                observations=sorted([r for r in rows if r['profile']==profile and r['static_threshold'] is not None],
                                    key=lambda r:r['static_threshold'])
                best=max(r['goodput_rps']['mean'] for r in observations)
                ax.errorbar([r['static_threshold'] for r in observations],
                    [r['goodput_rps']['mean']/best for r in observations],
                    yerr=[[(r['goodput_rps']['mean']-r['goodput_rps']['minimum'])/best for r in observations],
                          [(r['goodput_rps']['maximum']-r['goodput_rps']['mean'])/best for r in observations]],
                    fmt=style,capsize=2,label=profile)
            ax.set(xlabel='Admission threshold',ylabel='Goodput / trace-best tested fixed',
                   title='Different fixed-threshold preferences',xticks=[.8,.9,.95,.99],ylim=(0,1.05))
            ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower right')
            for ext in ('png','pdf'):fig.savefig(output/f'motivation_overview.{ext}',dpi=220)
            plt.close(fig)
    if summary['shared_threshold_tradeoff']:
        shared=summary['shared_threshold_tradeoff']
        fig,ax=plt.subplots(figsize=(6,3.6),constrained_layout=True)
        for profile in profiles:
            xs=[int(r['method'][6:])/100 for r in shared['candidates']]
            ax.plot(xs,[100*r['loss_by_trace'][profile] for r in shared['candidates']], 'o-', label=profile)
        ax.set(xlabel='Shared fixed threshold',ylabel='Goodput loss (%)',xticks=[.8,.9,.95,.99])
        ax.set_title("Relative to each trace's best tested fixed threshold",fontsize=9)
        ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend()
        for ext in ('png','pdf'):fig.savefig(output/f'shared_threshold_regret.{ext}',dpi=200)
        plt.close(fig)
    # Retain all prespecified amplitudes, including a sensitivity that does not
    # strengthen the effect. The old 1x trace is a historical single-run control.
    points = defaultdict(dict)
    for r in rows:
        amplitude = {'burst_train_1p5x':1.5, 'burst_train_2x':2}.get(r['profile'])
        if amplitude and r['method'] in ('static90','static99'): points[amplitude][r['method']] = r
    old = Path('benchmark_results/4090/kv_threshold_train_20260920/analysis/summary.json')
    if old.exists():
        for r in json.loads(old.read_text())['rows']:
            if r['stage']=='validation' and r['method'] in ('static90','static99'):
                points[1][r['method']] = {key: dict(mean=r[key]) for key in ('goodput_rps','recompute_over_useful')}
    fig, axes = plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
    for method in ('static90','static99'):
        for ax,key,factor,label in zip(axes,('goodput_rps','recompute_over_useful'),(1,100),
                                     ('TTFT <= 2 s goodput (req/s)','Recomputed / useful tokens (%)')):
            xs=sorted(a for a in points if method in points[a])
            ax.plot(xs,[factor*points[a][method][key]['mean'] for a in xs],'o-',label=method)
            ax.set(xlabel='Burst-size multiplier (1x: historical run)',ylabel=label,xticks=[1,1.5,2])
            ax.grid(alpha=.2);ax.legend()
    for ax in axes:ax.set_ylim(bottom=0)
    for ext in ('png','pdf'): fig.savefig(output / f'burst_amplitude.{ext}',dpi=200)
    plt.close(fig)
    aligned = defaultdict(lambda: defaultdict(list))
    for r in summary['rows']:
        amplitude = {'burst_train_1p5x':1.5, 'burst_train_2x':2}.get(r['profile'])
        if amplitude and r['method'] in ('static90','static99') and r['common_window']:
            aligned[amplitude][r['method']].append(r['common_window'])
    if old.exists():
        previous = json.loads((old.parent.parent/'suite.json').read_text())
        meta = previous['traces']['burst_train']['validation']
        for r in json.loads(old.read_text())['rows']:
            if r['stage']=='validation' and r['method'] in ('static90','static99'):
                aligned[1][r['method']].append(common_burst_window(Path(r['result']),meta))
    (output/'aligned_burst_windows.json').write_text(json.dumps(aligned,indent=2),encoding='utf-8')
    fig, axes = plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
    for method in ('static90','static99'):
        for ax,key,factor,label in zip(axes,('goodput_rps','sampled_recompute_over_useful'),(1,100),
                                     ('192 s / 1642 requests goodput (req/s)','Sampled recomputed / useful tokens (%)')):
            xs=sorted(a for a in aligned if method in aligned[a])
            ax.plot(xs,[factor*statistics.mean(r[key] for r in aligned[a][method]) for a in xs],'o-',label=method)
            ax.set(xlabel='Burst-size multiplier (1x: historical run)',ylabel=label,xticks=[1,1.5,2])
            ax.grid(alpha=.2);ax.legend()
    for ax in axes:ax.set_ylim(bottom=0)
    for ext in ('png','pdf'): fig.savefig(output / f'burst_amplitude_aligned.{ext}',dpi=200)
    plt.close(fig)
    suite=json.loads((root/'synthetic/suite.json').read_text())
    profiles=[('capacity_knee',suite['traces']['capacity_knee']['validation'])]
    previous_suite=Path('benchmark_results/4090/kv_threshold_train_20260920/suite.json')
    supplement_suite=root/'supplement/suite.json'
    extra=json.loads(supplement_suite.read_text())['traces'] if supplement_suite.exists() else {}
    if 'burst_train' in extra:
        profiles.append(('burst_train (1x)',extra['burst_train']['validation']))
    elif previous_suite.exists():
        profiles.append(('burst_train (1x)',json.loads(previous_suite.read_text())['traces']['burst_train']['validation']))
    profiles += [(name,suite['traces'][name]['validation']) for name in ('burst_train_1p5x','burst_train_2x')]
    if 'burst_train_compact_1p5x' in extra:
        profiles.append(('burst_train_compact_1p5x',extra['burst_train_compact_1p5x']['validation']))
    fig, axes=plt.subplots(len(profiles),1,figsize=(11,2*len(profiles)),sharex=True,constrained_layout=True)
    for ax,(name,meta) in zip(axes,profiles):
        trace=[json.loads(s) for s in Path(meta['path']).read_text().splitlines()]
        bins=[0]*192
        for row in trace:
            if row['warmup']:continue
            index=int(row['at_s']-meta['measurement_start_s'])
            if 0<=index<len(bins):bins[index]+=1
        ax.bar(range(192),bins,width=1,align='edge',color='#2563a6')
        ax.set(title=name,ylabel='Arrivals / second',xlim=(0,192))
        if 'burst' in name:ax.set_ylim(0,195)
        ax.grid(axis='y',alpha=.2)
    axes[-1].set_xlabel('Seconds since first measured arrivals')
    for ext in ('png','pdf'):fig.savefig(output/f'trace_profiles.{ext}',dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('benchmark_results/4090/motivation_20260920'))
    p.add_argument('--plots', action='store_true')
    a = p.parse_args()
    summary = collect(a.root)
    write_report(a.root, summary)
    if a.plots: draw(a.root, summary)
    print(json.dumps(dict(completed_results=summary['completed_results'], contrasts=summary['contrasts']), indent=2))
