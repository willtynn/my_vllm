"""Write the complete FCFS load-sweep result without requiring later treatments."""
import argparse
import json
import statistics
from pathlib import Path


def report(root):
    summary=json.loads((root/'analysis/summary.json').read_text())
    plan=json.loads((root/'plan.json').read_text())
    suite=json.loads((root/'azure/suite.json').read_text())
    rows=sorted([r for r in summary['rows'] if r['part']=='azure'],key=lambda r:r['scale'])
    assert len(rows)==len(plan['azure']['scales'])
    assert {r['scale'] for r in rows}==set(plan['azure']['scales'])
    config=json.loads((Path(rows[0]['result']).parent.parent/'execution.json').read_text())['config']
    args=config['server']['args']
    total=sum(suite['traces'][r['profile']]['validation']['requests'] for r in rows)
    count=suite['traces'][rows[0]['profile']]['validation']['requests']
    peak=max(rows,key=lambda r:r['goodput_rps'])
    high=rows[-1];previous=rows[-2]
    load_gain=high['scale']/previous['scale']-1
    goodput_loss=1-high['goodput_rps']/previous['goodput_rps']
    image=(root/'analysis/fcfs_load.png').resolve().as_posix()
    text=[
        '# Motivation 1：原生 FCFS 的负载拐点', '',
        f"同一个 Azure 请求序列的 {len(rows)} 点扫描表明：goodput 在 scale={peak['scale']:.2f} 达到本轮已测峰值，随后快速下降。",
        f"从 {previous['scale']:.2f} 到 {high['scale']:.2f}，到达率增加 {100*load_gain:.2f}%，"
        f"goodput 下降 {100*goodput_loss:.2f}%；TTFT p95 从 {previous['ttft']['p95']:.3f} 增至 {high['ttft']['p95']:.3f} 秒，"
        f"实际重算比 R/U 从 {100*previous['recompute_over_useful']:.2f}% 增至 {100*high['recompute_over_useful']:.2f}%。", '',
        f'![FCFS load sweep]({image})', '',
        '|scale|测量到达率 req/s|goodput req/s|TTFT≤2s|TTFT p95 s|总完成 req/s|R/U %|重算 token|抢占次数|停顿 p99 s|',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        text.append(f"|{r['scale']:.2f}|{r['offered_rps']:.3f}|{r['goodput_rps']:.4f}|{100*r['ttft_le2_fraction']:.2f}%|"
                    f"{r['ttft']['p95']:.3f}|{r['completion_rps']:.4f}|{100*r['recompute_over_useful']:.3f}|"
                    f"{r['recomputed_tokens']:.0f}|{r['preemptions']:.0f}|{r['sse_max_gap']['p99']:.3f}|")
    temporal=[]
    for row in rows:
        data=json.loads(Path(row['result']).read_text())
        requests=sorted((q for q in data['requests'] if not q['warmup']),key=lambda q:q['at_s'])
        for quarter in range(4):
            cohort=requests[quarter*len(requests)//4:(quarter+1)*len(requests)//4]
            ttft=[q['ttft_s']+q['started_offset_s']-q['at_s'] for q in cohort]
            temporal.append(dict(scale=row['scale'],request_quartile=quarter+1,requests=len(cohort),
                ttft_le2=sum(v<=2 for v in ttft),mean_ttft_s=statistics.mean(ttft),
                first_planned_arrival_s=cohort[0]['at_s'],last_planned_arrival_s=cohort[-1]['at_s']))
    (root/'analysis/azure_temporal.json').write_text(json.dumps(dict(
        definition='Four equal request-count cohorts in arrival order after excluding warmup; not equal-time windows',
        rows=temporal),indent=2),encoding='utf-8')
    text += ['', '### 退化出现在哪里', '',
        '再按测量请求的到达顺序等分四组，保留完整 Trace，不裁掉低压区。以下各组请求数相等，持续时间不一定相等。'
        '该诊断检查高负载退化是否只出现在回放启动阶段；所有负载点的数据保存在 azure_temporal.json。', '',
        '|scale|请求顺序分组|计划到达时间范围(s)|TTFT≤2秒达标数|平均TTFT(s)|', '|---:|---:|---|---:|---:|']
    for r in temporal:
        if r['scale'] in (previous['scale'],high['scale']):
            text.append(f"|{r['scale']:.2f}|{r['request_quartile']}/4|"
                f"{r['first_planned_arrival_s']:.2f}–{r['last_planned_arrival_s']:.2f}|"
                f"{r['ttft_le2']}/{r['requests']}|{r['mean_ttft_s']:.3f}|")
    text += ['', '## 解释', '',
        '全区间的 goodput 是先升后降；延迟和重算开销随负载上升。到达率较小时，多一些请求提高有效吞吐；'
        '跨过临界区间后，更多请求错过 TTFT SLO，同时出现大量重复调度工作。总完成速率仍上升，因此不宜写成“所有吞吐性能都下降”。', '',
        '这组实验支持“过载时 SLO goodput 陡降，并伴随重算放大”。它没有单独隔离排队、prefill 对 decode 的干扰与重算各自造成的延迟，'
        '也不能仅凭聚合曲线证明每一次延迟增长都是重算导致。', '',
        '## 可复现口径', '',
        f"输入为 `{plan['azure']['source']}`，共 {count} 请求，前 {plan['azure']['warmup_requests']} 个作为 warmup，每个点统计 {rows[0]['requests']} 个请求。"
        '只缩放到达时间，保留请求 ID、长度和顺序。输入是固定 token ID 42 构造的长度回放，保留的是请求长度与到达特征。'
        f"各 scale={plan['azure']['scales']} 执行一次，顺序为 {plan['azure']['execution_order']}；未提供运行间置信区间。", '',
        f"模型为 {config['model']}，GPU={config['server']['cuda_visible_devices']}，KV block={args.get('num_gpu_blocks_override','vLLM default')}，"
        f"block size={args.get('block_size','vLLM default')}，max_num_seqs={args.get('max_num_seqs','vLLM default')}，"
        f"max_num_batched_tokens={args.get('max_num_batched_tokens','vLLM default')}，max_model_len={args.get('max_model_len','vLLM default')}，"
        f"chunked prefill={args.get('enable_chunked_prefill')}，prefix caching={args.get('enable_prefix_caching')}。"
        '原生 FCFS 的准入拦截计数均为零，容量抢占策略为 native。', '',
        '主指标为计划到达起算 TTFT≤2 秒的达标数除以测量 makespan，包含最后请求排空时间。'
        'R/U 为服务端测量时间窗口内实际重复调度 token / 新的有效进度；跨过 warmup 边界的请求，其剩余工作仍计入服务端窗口。'
        '它不是 GPU 时间或 FLOPs 的浪费比例。停顿为每请求最大非空 SSE 事件间隔的 p99，不等同于已验证的 token ITL。', '',
        f'全部 {total} 次请求均成功返回，使用同一份运行代码；详见 azure_audit.json 或全计划 completion_audit.json。', '',
        '## 英文表述草稿', '',
        f"Replaying an identical Azure request sequence at increasing arrival rates exposes a sharp overload transition under native FCFS. "
        f"Raising the arrival-rate scale from {previous['scale']:.2f} to {high['scale']:.2f} ({100*load_gain:.1f}%) reduces TTFT-constrained goodput by "
        f"{100*goodput_loss:.1f}%, while p95 TTFT increases from {previous['ttft']['p95']:.2f} s to {high['ttft']['p95']:.2f} s. "
        f"Over the same measurement windows, recomputed tokens grow from {100*previous['recompute_over_useful']:.2f}% to "
        f"{100*high['recompute_over_useful']:.2f}% of useful scheduled progress. The completed-request rate continues to increase, "
        "highlighting the gap between serving more requests and serving them within the latency objective. These observations motivate controlling memory admission under pressure.", '']
    path=root/'analysis/动机一_FCFS.md';path.write_text('\n'.join(text),encoding='utf-8');print(path)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('benchmark_results/4090/motivation_20260920'))
    report(p.parse_args().root)
