# 三类 Trace 的调度对照实验

统一入口为 `experiment.py`；默认配置为 `configs/4090.yaml`。
本目录复用 `../motivation/runtime/` 的服务命令、SSE 回放和指标实现，以及
`../convert_azure_llm_trace.py` 的固定版本 Azure 数据读取，不依赖 `../temp/`。
调度器和已有 baseline 的实现没有修改。

## 默认实验

|Trace|结构|
|---|---|
|`azure`|Azure Conversation 第 0–5999 个请求，共 6000 个，前 60 个预热；scale=0.40|
|`capacity_knee`|2000 个请求，前 40 个预热；正式请求约 10 req/s，P≈512/O≈128，长度扰动 ±12.5%|
|`mixed`|capacity → Azure 高压片段 1 → capacity → Azure 高压片段 2 → capacity|

Azure 保留请求顺序、相对到达间隔与输入/输出长度。输入内容按现有协议由固定 token 构造，
不是原始 prompt 内容回放。前 6000 个请求的最大 P+O 为 **14089**，所以配置使用
`max_model_len=16384`，不截断、不删除长请求。scale=0.40 的到达跨度约 **3005.5 秒**。

统一资源：DeepSeek-R1-Distill-Llama-8B、GPU 0、端口 8025、2048 KV blocks、
block size 16、max_num_seqs 256、token budget 2048，启用 chunked prefill，关闭 prefix cache。
改变模型或资源后，应重新检查 capacity 的到达率是否仍处在所需压力区间。

五种 baseline 使用现有 `f1_config_4090.yaml` 中对应 treatment 的定义：

```text
fcfs
ema_utilization
concur_aimd
bidkv
oracle_rate_limited
```

本文方法默认使用现有 `full99`：`lyraserve_tail/full`，准入基础上限 0.99，
重算虚拟队列 drain ratio 0.1，gain 1。所有 Trace 使用同一套参数。
`treatments` 中可修改方法参数，公共资源只在 `server` 中修改。
没有固定阈值 baseline，也不搜索或绘制最佳阈值。

默认每个组合重复 **3 次，共 3×6×3=54 次回放**。
第一次 Azure FCFS 同时用于选片，是这 54 次中的一次，后续自动跳过已验证的完整结果。
第一次按配置顺序运行，之后的 Trace 和方法顺序由固定种子打乱；每个组合使用新服务。

## 准备和预览：不启动模型

所有命令从仓库根目录运行。Linux 推理环境需要本仓库 vLLM、PyYAML、aiohttp；
绘图额外需要 matplotlib。Windows 可执行 prepare、dry-run、分析和无 GPU 测试。

```bash
ROOT=benchmark_results/4090/evaluation_run_01

.venv/bin/python benchmarks/lyraserve_tail/evaluation/experiment.py prepare \
  --output "$ROOT"

bash benchmarks/lyraserve_tail/evaluation/run_all.sh \
  --output "$ROOT" --dry-run
```

原始 Azure CSV 默认读取 `benchmark_results/workloads/source/AzureLLMInferenceTrace_conv.csv`；
不存在时下载官方数据，并校验代码中固定的 SHA256。随后把 CSV、配置、生成 Trace、候选窗口、
生成/回放/调度源码哈希冻结到输出目录。

在 FCFS 观测产生前，prepare 只生成 Azure、capacity 和候选窗口。
**dry-run 不伪造高压验证结果，因此此时混合 Trace 的命令仍待选片。**

## 一键运行

```bash
bash benchmarks/lyraserve_tail/evaluation/run_all.sh \
  --output "$ROOT" --plots
```

完整流程：准备输入 → 运行 Azure FCFS 第一次重复 → 验证并冻结高压片段 → 生成混合 Trace →
运行剩余组合 → 审计 → 指标报告与图表。
如果没有找到两个满足条件且不重叠的片段，流程会停止并输出选片诊断，
不会降低条件或用未经验证的窗口冒充高压阶段。

## 分步运行、检查和续跑

```bash
# 只运行第一个 Azure FCFS，并自动选片、生成 mixed。
.venv/bin/python benchmarks/lyraserve_tail/evaluation/experiment.py calibrate \
  --output "$ROOT"

# 如果已经单独跑完 Azure FCFS 第一次重复，则只做离线选片。
.venv/bin/python benchmarks/lyraserve_tail/evaluation/experiment.py select \
  --output "$ROOT"

# 查看所有候选窗口的 FCFS 证据：selection_diagnostics.json
# 查看冻结的两个片段：selection.json

# 选择一个 Trace 类别；也可用 --method fcfs --repeat 1 过滤。
.venv/bin/python benchmarks/lyraserve_tail/evaluation/experiment.py run \
  --output "$ROOT" --group mixed

# Azure 和 capacity 可以在选片之前独立运行。
.venv/bin/python benchmarks/lyraserve_tail/evaluation/experiment.py run \
  --output "$ROOT" --group capacity

# 完整审计要求全部 54 个结果齐全；部分组可使用同样的 --group/--method/--repeat。
.venv/bin/python benchmarks/lyraserve_tail/evaluation/experiment.py audit \
  --output "$ROOT" --check-current-sources

.venv/bin/python benchmarks/lyraserve_tail/evaluation/experiment.py analyze \
  --output "$ROOT" --plots

# 仅查看已有结果，报告会明确标明未完成的范围。
.venv/bin/python benchmarks/lyraserve_tail/evaluation/experiment.py analyze \
  --output "$ROOT" --allow-partial
```

重复同一个命令可以续跑。只有配置、Trace、源码和执行记录一致且每个请求完整成功时才跳过。
失败/残缺的 `.partial` 不作为完成结果；同一组合重跑时写入新的 partial。
如果正式 `result.json` 损坏则报错，不默默覆盖。
修改 scale、种子、方法、公共资源、重复次数或源码后必须使用新的输出目录。
同一 GPU 使用与 motivation 相同的文件锁，避免两个入口同时运行。

## 高压窗口与拼接规则

默认在 Azure 计量区间扫描 **60 秒窗口、15 秒步长**；每个窗口至少 40 个请求，
额外保留前面的 **15 秒前导片段**。记录输入 token/s、输出 token/s、长输出请求比例。
三个描述量的经验百分位取平均作为候选排序分数，分数不使用本文方法的结果。

用第一次完整 Azure FCFS 的资源观测筛选：

- 时间采样覆盖率至少 95%。
- 窗口内 KV 使用率≥0.90 的时间占比至少 30%。
- 平均 waiting≥1，或者观察到至少 1 次抢占。

选择按上述候选分数排序、连同前导片段互不重叠的两个窗口；最后按源时间排序编号。
完整候选与未通过原因所需的观测数值都保留在 `selection_diagnostics.json` 中。
也可以在 `selection.manual_starts_s` 指定两个**缩放后 Azure 时间轴上的压力窗口起点**，
它们同样必须通过观测验证。通过一次 FCFS 窗口检查，不保证拼接后仍然有相同压力；
混合实验报告会保留实际资源曲线，用于检查前导长度与阶段压力。

每个 capacity 阶段默认 **60 秒**。两个 Azure 阶段各为 15+60=75 秒，
整条 mixed 约 330 秒正式阶段，包含 1800 个 capacity 请求及所选 Azure 请求，另外 40 个预热。
请求总数由源片段决定，不为了凑数修改到达间隔。capacity 与 Azure 按阶段替换，不叠加到达流。

所有阶段边界提前冻结；边界处不排空、不重启、不清缓存、不重置控制器。
仅整条 Trace 开头预热，阶段标签不会发送给调度器。
把 `mixed.orders` 改为 `[[0, 1], [1, 0]]` 可增加反向插入对照；
两条混合 Trace 使用同样的 Azure 片段和 capacity 长度序列。

## 修改配置

复制 `configs/4090.yaml`，通过 `--config 新配置.yaml --output 新目录` 运行。
主要参数如下：

|配置项|作用|
|---|---|
|`workloads.azure`|起点、请求数、到达 scale、预热数、原始 CSV 路径|
|`workloads.capacity`|请求数、种子、到达率、输入/输出长度分布|
|`workloads.selection`|窗口长度、前导长度、步长、选片数与 FCFS 观测判据|
|`workloads.mixed`|capacity 阶段时长、预热数、种子与 Azure 插入顺序|
|`experiment`|重复次数、方法列表、运行顺序种子、单次回放超时|
|`treatments`|已有方法的参数；不包含公共硬件资源|
|`server` / `replay`|模型服务资源、端口、SLO、采样间隔与单请求超时|

只需一个 scale 时保持单值配置；不同 scale 使用不同配置副本和输出目录。
方法定义可调整，但保留五种指定 baseline；更改公共资源必须对所有方法一致。

## 输出和指标

```text
OUTPUT/
  input_config.yaml / runtime_config.yaml
  source_sha256.json
  inputs/azure_source.csv
  prepared.json                  # Azure/capacity 输入
  candidates.json
  selection_diagnostics.json
  selection.json                 # 窗口、FCFS 观测与证据文件哈希
  manifest.json                  # 选片后的完整三类 Trace
  workload/*.jsonl
  runs/<trace>/repeat_XX/<method>/
    execution.json / server.log / replay.log / result.json
  analysis/
    audit.json
    all_summary.json / all_report.md
    all_goodput.png / all_goodput.pdf
    all_<trace>_repeat_XX_timeline.png
```

主指标是**计划到达起算 TTFT≤2 秒的请求数 / 计量总时长（包含排空）**；
客户端晚发送造成的延迟也算入 TTFT。报告同时给出 TTFT、E2E、完成速率、生成停顿、R/U 和抢占。
停顿是每请求最大非空 SSE 事件间隔，不能直接称为逐 token ITL。

阶段统计按请求到达时的阶段归组，保留跨阶段完成的完整响应；不按完成时间归组，
也不把每个阶段单独排空后的比率称作可相加的阶段 goodput。
资源曲线包含 KV、waiting、准入阈值、累计抢占/重算及 10 秒到达桶的 TTFT p95。
曲线中的阈值是控制行为观测，不进行最优阈值搜索。

`oracle_rate_limited` 按完整请求长度预留 KV。在本回放中 `max_tokens` 等于指定输出长度且强制生成，
所以它具有长度信息优势；这是一个对照机制，不是 goodput 严格上界。
服务端计数器可能包含尚在执行的预热请求，报告对此保留说明。

## 无 GPU 检查

```bash
.venv/bin/python -m unittest discover \
  -s benchmarks/lyraserve_tail/evaluation/tests -v
```

测试使用显式合成观测，检查选片、切换边界、跨阶段指标、续跑、失败拒绝和服务清理；
它们不是实验结果。缓存存在时额外验证官方 Azure 前 6000 个请求；测试不会自动下载数据或启动模型。
