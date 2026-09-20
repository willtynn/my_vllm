# Motivation：负载压力与阈值取舍

本轮新增的实验源码位于此目录，不修改调度器。实验计划由 `plan.json` 给出，生成后冻结在结果目录；修改参数后必须使用新的 `--output`/`--root`。

本页介绍 RTX 4090 的 Azure / 合成 Trace 实验。此目录原有的 BurstGPT 脚本及其配置保留，原说明移至 [README_burstgpt.md](README_burstgpt.md)；旧分析中的 goodput 指标定义不同，不能混入本页的 TTFT≤2 秒达标吞吐。

## 实验问题与预先确定的对照

1. 同一 Azure 片段（第 1152 个请求起，共 1200 个，前 60 个为 warmup），只缩放到达时间。scale 为 0.30、0.32、0.34、0.36、0.38、0.40，越大则负载越高。每点执行一次原生 FCFS，执行顺序打散为 0.40、0.30、0.36、0.32、0.38、0.34。
2. `capacity_knee` 保持前次生成输入不变；`burst_train_1p5x` 把每次突发由约 91.2 个请求增加至 136.8 个，仍压缩在 1 秒内，间隔由 8 秒增加至 12 秒。每三个突发后空一个周期，长期平均负载仍为 8.55 req/s。两者分别测试 FCFS、0.80、0.90、0.95、0.99，每份 Trace 为 40 warmup + 1960 测量请求。
3. `burst_train_2x` 为预先指定的敏感性检查：每次约 182.4 个请求，周期 16 秒，长期平均不变，只测试 0.90 和 0.99。原始 `burst_train` 保留为历史对照，不覆盖。
4. 对前两种合成 Trace 的 0.90、0.99 再执行一次，方法顺序与第一遍相反。全计划 22 次回放、39200 个请求。两次运行的范围不是置信区间，不能替代更大规模的重复实验。

保持长期平均负载不变并不保证有限 Trace 的实际平均值完全相同（最后可能是不完整 train），也不保证恢复间隔足够；分析逐次检查下一 train 前最后一秒是否 KV/RUNNING/WAITING 全空。

额外对齐窗口在三个突发版本尚未开始新回放之前确定：取周期 32、48、64 秒的最小公倍数 192 秒，恰好包含同样的前 1642 个测量请求。报告这一窗口的 goodput 并验证请求已完成、队列已排空；采样计数器的 R/U 使用窗口内首末样本，精确覆盖时间记录在 JSON。另报告每个完整 train 的达标数和完整周期 goodput，保留全程指标。

主指标为计划到达起算的 TTFT≤2 秒 goodput，分母包括排空。同时检查 TTFT 达标率、总完成速率、TTFT/E2E、生成停顿、实际重复调度量 R/U、抢占数和资源占用。生成停顿是每请求最大非空 SSE 事件间隔的分布，尚未验证为逐 token ITL。控制器参数 β 与 R/U 不能互换。

原生 FCFS 的指标中也导出默认 admission_threshold gauge，但该策略不执行阈值准入；分析会验证准入拦截计数为零。

## 在 alias 运行

### 记录在案的补充实验

初始 22 次计划中的 1.5x 突发出现反例：0.99 的 TTFT goodput 高于 0.90。保留这些结果后，增加独立冻结的 `supplement.json`，补做 7 次回放：

- 原始 `burst_train`（输入逐字节等同上一轮）：FCFS、0.80、0.90、0.95、0.99 全对照。0.99→0.90 的执行次序反转上一轮参考实验；旧参考结果仍单独保存。
- `burst_train_compact_1p5x`：与初始 1.5x 版本有相同的 137 左右请求/突发、48 秒 train 周期、请求长度序列和长期平均负载。只把 train 内三个突发的开始时间从 0/12/24 秒移到 0/8/16 秒，测试 0.99 和 0.90，诊断组内重叠的作用。

合计 29 次回放、53200 次请求，不能将这 7 次补充实验称为最初就预先确定。补充计划与触发它的结果单独记录；不会覆写原始计划或输入。一键入口包含补充实验；分步入口需另外运行 `run_supplement.py`。

```bash
cd /home/jacazjx/my_vllm
bash benchmarks/lyraserve_tail/motivation/run_all.sh
```

上述入口包含生成、运行、分析与完整计划审计；原配置下可断点续跑。分步运行如下：

修改参数后使用新目录，例如 `bash benchmarks/lyraserve_tail/motivation/run_all.sh benchmark_results/4090/motivation_repeat2`。第二参数可指定主计划 JSON，第三参数可指定匹配的补充计划；第三参数设为 `-` 可以跳过本轮专用补充实验。补充实验校验了两种 1.5x Trace 的匹配关系，修改主 Trace 结构后需同步修改补充计划或跳过它。

```bash
.venv/bin/python benchmarks/lyraserve_tail/motivation/prepare.py
.venv/bin/python benchmarks/lyraserve_tail/motivation/run.py --dry-run
flock -n benchmark_results/4090/motivation_20260920/gpu.lock \
  .venv/bin/python -u benchmarks/lyraserve_tail/motivation/run.py
flock -n benchmark_results/4090/motivation_20260920/gpu.lock \
  .venv/bin/python -u benchmarks/lyraserve_tail/motivation/run_supplement.py
.venv/bin/python benchmarks/lyraserve_tail/motivation/analyze.py
.venv/bin/python benchmarks/lyraserve_tail/motivation/burst_structure.py
.venv/bin/python benchmarks/lyraserve_tail/motivation/phase_diagnostics.py
.venv/bin/python benchmarks/lyraserve_tail/motivation/audit.py --check-current-sources
```

运行器只跳过与原 execution 指纹完全一致的完整结果。`--part azure|synthetic|repeat` 可以分组执行；同一 GPU 串行执行，勿与正在运行的任务并发。`--part synthetic` 不包含第二遍对照，`--part all` 包含全部组。

已有 matplotlib 的环境可使用 `analyze.py --plots` 输出 PNG 和 PDF。alias 的推理虚拟环境不要求安装绘图库，可以将结果同步到本地绘图。完整结果另以 `audit.py` 检查，不能只靠部分结果目录数量判断结束。

`motivation_overview.png/.pdf` 是双面板主图：左侧为 FCFS 的负载扫描，右侧为各 Trace 相对自身最好已测固定阈值的 goodput；原始绝对值、生成停顿和重算曲线另保留在详细图中。

本轮完整计划通过审计后，可用 `part1_report.py` 生成六点 Azure 扫描的说明，用 `report.py` 生成合并的中文实验报告；两者均接受 `--root`。报告保留反例、追加实验的原因及逐请求 SLO 差异。`burst_structure.py --plots` 另外绘制每组三次突发的达标数分解。`phase_diagnostics.py` 读取各次突发到来前最近的 KV/RUNNING/WAITING 采样，用于解释残留状态，不能当作请求耗时的因果分解。

## 解释边界

- 不预设所有指标单调变化；总完成速率可能仍上升，goodput 也可能先升后降。
- 同时报告所有预定负载点和突发强度。若更大突发没有扩大 0.90 与 0.99 的差异，应如实报告。
- 两种 Trace 的最佳固定阈值不同，可以支持研究自适应准入；不能单独证明动态方法更优。最终需要相同 Trace、重复运行的动态方法对照。
- R/U 与延迟同时增加表明额外计算开销与性能恶化共现，不足以单独把所有延迟增量归因为重算。
