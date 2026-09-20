"""Build the final motivation report from audited results, retaining all variants."""
import argparse
import json
import statistics
from pathlib import Path


def report(root):
    output = root / 'analysis'
    summary = json.loads((output / 'summary.json').read_text())
    audit = json.loads((output / 'completion_audit.json').read_text())
    assert audit['all_passed'] and audit['full_plan_checked']
    assert summary['completed_results'] == summary['planned_results'] == audit['planned_runs']
    assert not summary['missing_registered_results']
    rows, aggregates = summary['rows'], summary['aggregates']
    for row in rows:
        if row['common_window']:
            assert row['common_window']['all_cohort_requests_finished']
            assert row['common_window']['idle_last_second']
    azure = sorted((r for r in rows if r['part'] == 'azure'), key=lambda r: r['scale'])
    previous, high = azure[-2:]
    fixed = {p: {r['method']: r for r in aggregates if r['profile'] == p and r['static_threshold'] is not None}
             for p in {r['profile'] for r in aggregates if r['part'] != 'azure'}}
    best = {p: max(v.values(), key=lambda r: r['goodput_rps']['mean']) for p, v in fixed.items()}

    def image(name):
        return f'![{name}]({(output / (name+".png")).resolve().as_posix()})'

    def link(name):
        return f'[{name}]({(output/name).resolve().as_posix()})'

    text = ['# 论文 Motivation：负载拐点与准入阈值的工作负载依赖', '',
        f"本轮完成 {audit['runs']} 次回放、{audit['requests']} 次请求，其中 {audit['measured_requests']} 次用于请求级指标；"
        '全部成功返回，输入、配置和运行源码一致性审计通过。调度器未修改。', '',
        image('motivation_overview'), '',
        '## 1. 同一 Trace 增加负载：出现 goodput 拐点', '',
        f"Azure 同一请求序列从 scale={previous['scale']:.2f} 增加到 {high['scale']:.2f}，到达率增加 "
        f"{100*(high['scale']/previous['scale']-1):.2f}%，TTFT≤2 秒 goodput 从 {previous['goodput_rps']:.4f} "
        f"降至 {high['goodput_rps']:.4f} req/s（下降 {100*(1-high['goodput_rps']/previous['goodput_rps']):.2f}%）。"
        f"TTFT p95 从 {previous['ttft']['p95']:.3f} 增至 {high['ttft']['p95']:.3f} 秒，实际重算比 R/U 从 "
        f"{100*previous['recompute_over_useful']:.2f}% 增至 {100*high['recompute_over_useful']:.2f}%。", '',
        image('fcfs_load'), '',
        '应表述为“跨过负载临界区间后，SLO goodput 陡降并伴随重算放大”。全扫描中 goodput 先升后降，'
        '总完成速率仍上升，不能写成所有吞吐指标在整个区间持续下降。该实验观察到共现，尚未隔离重算、排队和批处理干扰各自的因果贡献。', '',
        f"六个负载点和完整口径见 {link('动机一_FCFS.md')}。", '',
        '## 2. 固定阈值的选择依赖 Trace', '',
        '下表为每个配置的运行级 goodput 均值，单位 req/s；括号为重复次数。0.80/0.95 和原始 burst_train 本轮各一次，'
        'capacity_knee 与 1.5x 的 0.90/0.99 各两次。历史结果另行保留，不混入本轮均值。', '',
        '|Trace|FCFS|0.80|0.90|0.95|0.99|已测固定方法中的最高均值|',
        '|---|---:|---:|---:|---:|---:|---|']
    order = [p for p in ('capacity_knee', 'burst_train', 'burst_train_1p5x', 'burst_train_2x', 'burst_train_compact_1p5x') if p in fixed]
    for profile in order:
        values = {r['method']: r for r in aggregates if r['profile'] == profile}
        cells = [f"{values[m]['goodput_rps']['mean']:.4f} ({values[m]['n']})" if m in values else '未测'
                 for m in ('fcfs', 'static80', 'static90', 'static95', 'static99')]
        text.append(f"|{profile}|"+'|'.join(cells)+f"|{best[profile]['method']}|")
    text += ['', '2x 和 compact 只比较了 0.90/0.99，不能把胜者称为整个阈值空间的最优值。', '']
    if 'burst_train' in fixed:
        text += [image('reference_threshold_tradeoff'), '']
    shared = summary['reference_shared_threshold_tradeoff']
    if shared:
        selected = shared['minimax_tested_fixed']
        a, b = best['capacity_knee'], best['burst_train']
        text += [f"capacity_knee 的最高均值来自 {a['method']}，原始 burst_train 来自 {b['method']}。"
            f"在四个已测阈值中，若两种 Trace 共用一个固定值，最小化最坏相对损失的选择是 {selected['method']}，"
            f"仍有一种 Trace 损失 {100*selected['worst_loss']:.2f}% goodput。损失基准是各 Trace 已测固定方法的最高均值，"
            '不是连续参数空间的理论最优值。', '',
            '|共用阈值|capacity_knee 损失|原始 burst_train 损失|两者最坏损失|',
            '|---|---:|---:|---:|']
        for c in shared['candidates']:
            text.append(f"|{c['method']}|{100*c['loss_by_trace']['capacity_knee']:.2f}%|"
                        f"{100*c['loss_by_trace']['burst_train']:.2f}%|{100*c['worst_loss']:.2f}%|")
        text += ['', image('reference_shared_regret'), '']
    text += ['## 3. 加大突发的结果不是单调的', '',
        '所有突发 Trace 的测量请求均为 512 输入 / 128 输出 token、长期平均 8.55 req/s、每组三个约 1 秒突发。'
        '原始版本每次约 91 个请求，开始于组内 0/8/16 秒，组周期 32 秒；1.5x 每次约 137 个，'
        '开始于 0/12/24 秒，组周期 48 秒；2x 每次约 182 个，开始于 0/16/32 秒，组周期 64 秒。'
        '因此放大突发时也延长了间隔，不能只用“突发更大”解释结果。', '',
        '额外 compact 诊断与 1.5x 保持相同请求序列、每次突发大小和 48 秒组周期，只把三个开始时刻改为 0/8/16 秒。'
        '它是在看到 1.5x 反例之后追加的诊断；原始 burst_train 的全阈值重跑也属于追加实验。原始 22 次计划与追加 7 次计划均冻结留档。', '',
        '|Trace|0.90 相对 0.99 的 goodput 变化|解释边界|', '|---|---:|---|']
    for p in order:
        if p.startswith('burst'):
            gain = fixed[p]['static90']['goodput_rps']['mean']/fixed[p]['static99']['goodput_rps']['mean']-1
            text.append(f"|{p}|{100*gain:+.2f}%|{'0.90 更高' if gain>0 else '0.99 更高'}，保留该方向|")
    if 'burst_train_compact_1p5x' in fixed:
        wide=fixed['burst_train_1p5x']['static99']
        compact=fixed['burst_train_compact_1p5x']['static99']
        text += ['', f"匹配诊断中，0.99 在较宽间隔与 compact 版本上的实际 R/U 分别为 "
            f"{100*wide['recompute_over_useful']['mean']:.3f}% 和 {100*compact['recompute_over_useful']['mean']:.3f}%，"
            f"goodput 分别为 {wide['goodput_rps']['mean']:.4f} 和 {compact['goodput_rps']['mean']:.4f} req/s "
            f"（变化 {100*(compact['goodput_rps']['mean']/wide['goodput_rps']['mean']-1):+.2f}%）。"
            '两个 Trace 保持相同的突发大小、组周期和请求长度序列，改变的是组内后两次突发的到达时间。'
            '这说明重算总量之外，到达时间与请求完成进度的相对关系也会影响 SLO。']
    text += ['', '1.5x 的反例也必须出现在论文或补充材料中：相近的重算比例不对应相同的阈值排名。'
        '2x 的比较可以检验更强突发，但不能删掉 1.5x 后宣称“突发越大，高阈值就越差”。', '',
        image('threshold_tradeoff'), '',
        '## 4. 排名差来自哪些请求', '',
        '另外比较所有突发版本前 192 秒的同一批 1642 个请求。192 秒是各组周期的公倍数，'
        '在合成实验开始前已记录该分析窗口。检查每个版本的窗口内请求均完成且最后一秒排空，排除末尾不完整组对排名的影响。', '',
        image('burst_positions'), '',
        '逐请求配对把结果分为双方都达标、仅 0.90 达标、仅 0.99 达标和双方都不达标；'
        '净 goodput 差正好等于两类独有达标数之差除以 192 秒。下面给出每次回放的原始计数。', '',
        '|Trace|轮次|仅 0.90 达标|仅 0.99 达标|0.90−0.99 goodput|', '|---|---|---:|---:|---:|']
    structure = json.loads((output/'burst_structure.json').read_text())
    for r in structure:
        text.append(f"|{r['profile']}|{r['run']}|{r['counts']['only90']}|{r['counts']['only99']}|{r['goodput90_minus99']:.4f}|")
        if r['goodput90_minus99']==0:
            selected=[row for row in rows if row['profile']==r['profile'] and row['run']==r['run']
                      and row['method'] in ('static90','static99')]
            counts=[round(row['requests']*row['ttft_le2_fraction']) for row in selected]
            if len(counts)==2 and counts[0]==counts[1]:
                text += ['', f"{r['profile']} / {r['run']} 中，两个阈值全程都只有 {counts[0]} 个请求满足 TTFT SLO，"
                    '192 秒窗口内的达标数也相同。该配置的全程 goodput 微小差别来自 makespan，'
                    '不能解释为某个阈值让更多请求达标。', '']
    text += ['', '再看每组第二次突发：下表直接使用原始请求完成时间，统计上一波旧请求在新突发开始后 2 秒内的完成数。'
        '这是统一的 2 秒观察窗，而非突发内每个请求各自的截止时间。', '',
        '|Trace|方法|第二次突发到来时旧请求未完成数|随后2秒旧请求完成数|', '|---|---|---:|---:|']
    phases = json.loads((output/'phase_diagnostics.json').read_text())
    for p in order:
        for m in ('static90', 'static99'):
            observations = [o for r in phases if r['profile']==p and r['method']==m and r['slot']==2
                            for o in r['observations']]
            if observations:
                text.append(f"|{p}|{m}|{statistics.mean(o['old_pending'] for o in observations):.2f}|"
                            f"{statistics.mean(o['old_completed_within_2s'] for o in observations):.2f}|")
    text += ['', '旧请求的数量不能完全反映它们将以什么速度完成并释放 KV。'
        '对于相同长度的突发请求，队列长度相近但执行进度不同，也会使后续请求的准入机会不同。', '',
        f"组内三次突发的达标数见 {link('burst_structure.md')}，到达前的 KV/RUNNING/WAITING 采样见 {link('phase_diagnostics.md')}。", '',
        '这些分解说明 SLO 排名取决于哪些请求跨过截止时间；它们没有测出每个请求因重算多等待了多少秒。'
        '降低阈值会延后 WAITING 的准入，也可能减少驻留竞争和后续重复工作，这两项对首 token 达标数的作用相反。'
        '仅控制重算量的大小，无法确定哪一项在当前到达结构下占主导。', '',
        '## 5. 重算比例能否定为统一目标', '',
        '|Trace|最高均值对应的已测固定方法|该配置实际 R/U 均值|每请求最大 SSE 停顿 p99 的运行均值(s)|',
        '|---|---|---:|---:|']
    for p in order:
        r = best[p]
        text.append(f"|{p}|{r['method']}|{100*r['recompute_over_useful']['mean']:.3f}%|{r['sse_max_gap']['mean']:.3f}|")
    cap = fixed['capacity_knee']['static99']
    if cap['n'] > 1:
        text += ['', f"重复性方面，capacity_knee / 0.99 的 goodput 范围为 "
            f"{cap['goodput_rps']['minimum']:.4f}–{cap['goodput_rps']['maximum']:.4f} req/s，"
            f"而 R/U 范围为 {100*cap['recompute_over_useful']['minimum']:.3f}%–"
            f"{100*cap['recompute_over_useful']['maximum']:.3f}%。"
            '稳定的 goodput 不一定对应稳定的精确重算比例；这里的范围只有少量重复，不能作为置信区间。']
    text += ['', '目前只能给出这些配置各自的观察值，不能据此确定通用的最佳 R/U 区间。'
        '重算可以作为资源竞争信号，但既不能把它压到零视为最优，也不能把控制器参数 β=0.1 解读为实际允许 10% 重算。'
        '对 TTFT 更好的配置，生成停顿可能更差；本轮尚未约定生成侧 SLO，因此不把生成停顿达标与否并入主 goodput。', '',
        '## 6. 对论文动机与下一步的含义', '',
        '动机可以组织为：原生调度在负载临界区出现 SLO goodput 崩塌；内存准入能够改变这一取舍；'
        '不同到达结构需要不同的准入强度，因此值得研究在线自适应准入。', '',
        '跨 Trace 的最佳固定阈值不同，并不单独证明动态方法优于固定阈值。下一步应在一条包含阶段切换的 Trace 上，'
        '对比动态方法、完整固定阈值网格、FCFS，以及作为参考上界的逐阶段最佳固定选择，报告切换代价、整体 goodput 和生成停顿。'
        '这属于后续实验建议，本轮没有运行动态控制器，也没有启动额外阶段切换实验。', '',
        '## 可复现设置与统计口径', '',
        '- GPU 为 RTX 4090，模型为 DeepSeek-R1-Distill-Llama-8B；KV 2048 blocks、block size 16、max model length 8192、'
        'max_num_seqs 256、max_num_batched_tokens 2048，开启 chunked prefill，关闭 prefix caching。固定 token ID 42 构造长度回放。',
        '- Azure 每点 1200 请求，前 60 个 warmup；合成 Trace 每次 2000 请求，前 40 个 warmup（128 输入 / 32 输出 token）。'
        'Azure 只缩放到达时间；相同 Trace 的各方法使用相同请求 ID、长度、顺序和计划到达时间。',
        '- 主 goodput = 计划到达起算 TTFT≤2 秒的测量请求数 / 测量 makespan，包含排空。192 秒固定窗口是另一个明确标注的辅助口径。',
        '- R/U = 服务端测量时间窗口内实际重复调度 token / 新的有效进度，不是 FLOPs 或 GPU 时间比例；'
        '跨过 warmup 边界的在途请求剩余工作仍可能计入该服务端窗口。',
        '- 固定阈值用于 WAITING 当前 prefill 块的准入，RUNNING 持续 decode 后 KV 占用可以超过阈值；'
        '0.90 不意味着全过程 KV 占用硬限制在 90%。原生 FCFS 的阈值 gauge 无控制效力，已核查准入拦截计数为零。',
        '- 停顿为每请求最大非空 SSE 事件间隔，尚未验证为逐 token ITL。图中重复范围为 min–max，不是置信区间；'
        '本轮重复次数较少，合成 Trace 经过构造，不能外推自然流量中的发生频率。', '',
        f"完整逐次指标：{link('metrics.md')}；机器可读数据：{link('summary.json')}；完整审计：{link('completion_audit.json')}。", '',
        '## 重新运行', '',
        '使用新输出目录执行真正的重新回放；原目录只会校验并跳过一致的已完成结果。', '',
        '```bash', 'cd /home/jacazjx/my_vllm',
        'bash benchmarks/lyraserve_tail/motivation/run_all.sh \\',
        '  benchmark_results/4090/motivation_repeat2', '```', '',
        '参数位于 `benchmarks/lyraserve_tail/motivation/plan.json` 和 `supplement.json`。'
        '第二、第三个位置参数可替换这两份计划；第三个参数设为 `-` 可跳过本轮专用补充实验。', '']
    path = output/'实验结论.md'
    path.write_text('\n'.join(text), encoding='utf-8')
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('benchmark_results/4090/motivation_20260920'))
    report(parser.parse_args().root)
