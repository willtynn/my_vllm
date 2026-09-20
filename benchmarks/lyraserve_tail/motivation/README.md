# Motivation：可复用的 Trace 与实验包

本目录包含 Trace、生成代码、配置、服务启动与回放、指标分析和校验代码。
当前入口不读取旧结果目录作为实验输入，也不依赖 `kv_plateau` 或 `kv_threshold_sweep` 的脚本。
推理使用本仓库的 vLLM；调度器源码不在本次整理中修改。

## 两个实验问题

|组|Trace 与方法|默认次数|
|---|---|---:|
|`load_scan`|同一 Azure 片段，scale 0.30/0.32/0.34/0.36/0.38/0.40，原生 FCFS|6|
|`threshold_compare`|Azure scale 0.40、capacity_knee，各比较固定 0.90/0.99，各重复两次|8|

完整默认计划共 **14 次回放、20,000 个请求**。第二轮反转阈值及 Trace 顺序。
负载扫描每次重复内复用一个 FCFS 服务；固定阈值每个 Trace/阈值/重复使用新服务，与已验证实验一致。

主指标：从计划到达起算，TTFT≤2 秒的达标请求数 / 计量总时长，分母包含排空。
同时报告 TTFT/E2E 分布、生成停顿、实际重算量 R/U、抢占和总完成速率。
生成停顿为每请求最大非空 SSE 间隔，未验证为逐 token ITL。

## 目录

```text
motivation/
  experiment.py               # 统一入口：prepare / run / audit / analyze / all / reference
  run_all.sh                  # 一键运行、审计、分析
  analysis.py                 # 指标与 PNG/PDF 图表
  configs/4090.yaml           # 主实验参数入口
  configs/bursts_4090.yaml    # 可选突发对照，不在默认主计划中
  runtime/                    # 本包使用的服务、回放、指标及生成模块
  traces/source/              # Azure 原始长度与时序片段
  traces/frozen/              # 6 个 Azure scale + capacity_knee，共 7 条已验证 Trace
  traces/supplemental/        # 原始 burst_train、1.5x、2x、compact 1.5x
  traces/manifest.json        # 所有内置输入的 SHA256
  tests/                     # 不需要 GPU 的回归检查
  reference/                 # 已验证结果索引、主图和早期探索的紧凑记录
  legacy/20260920/            # 整理前脚本快照，仅用于追溯
```

## 在 alias 上运行

```bash
cd /home/jacazjx/my_vllm
ROOT=benchmark_results/4090/motivation_run_01

# 生成、冻结输入并预览命令，不启动服务。
bash benchmarks/lyraserve_tail/motivation/run_all.sh --output "$ROOT" --dry-run

# 完整执行，完成后自动审计、生成指标报告。
bash benchmarks/lyraserve_tail/motivation/run_all.sh --output "$ROOT"
```

也可以分组执行，两组使用同一个 ROOT、同一个配置即可补齐完整计划：

```bash
bash benchmarks/lyraserve_tail/motivation/run_all.sh --output "$ROOT" --group load_scan
bash benchmarks/lyraserve_tail/motivation/run_all.sh --output "$ROOT" --group threshold_compare

# 两组完成后，检查完整计划并生成完整报告。
.venv/bin/python benchmarks/lyraserve_tail/motivation/experiment.py audit \
  --output "$ROOT" --check-current-sources
.venv/bin/python benchmarks/lyraserve_tail/motivation/experiment.py analyze --output "$ROOT"
```

单组完成时报告会明确标记整个计划尚未完成，不把已启动任务的完成等同于完整计划完成。
已有结果只有在配置、Trace、运行源码及请求完整性均一致时才会跳过；参数改变必须使用新 ROOT。
运行时对同一 GPU 配置加文件锁，跨输出目录生效；仍需避免与其他不使用本入口的 GPU 实验并行。
默认端口 8025、GPU 0。全部推理入口面向 Linux；prepare/analyze/无 GPU 测试也可在 Windows 上使用。

## 修改参数

复制 `configs/4090.yaml` 到本目录下的新配置，然后通过 `--config` 指定：

```bash
bash benchmarks/lyraserve_tail/motivation/run_all.sh \
  --config benchmarks/lyraserve_tail/motivation/configs/my_experiment.yaml \
  --output benchmark_results/4090/motivation_custom --dry-run
```

- 模型、GPU、端口、KV blocks、token budget：修改 `model`、`server`。
- SLO：修改 `replay.ttft_slo_s`，生成报告按该值计算，不固定写死 2 秒。
- Azure scale：同步修改 `motivation.azure.scales` 和 `execution_order`。仅缩放到达时间，保留请求 ID 与长度。
- 阈值：修改 `motivation.threshold_compare.thresholds`，例如 `[0.80, 0.90, 0.95, 0.99]`；`include_fcfs: true` 可在对照组加入原生 FCFS。
- 重复次数：分别修改 `load_scan.repeats` 和 `threshold_compare.repeats`。
- 合成 Trace：修改 `synthetic` 的随机种子、请求数、`profiles` 中的速率、长度与扰动；在 `threshold_compare.profiles` 选择要测试的 Trace 名。
- Azure 输入路径相对于本 motivation 目录解析。输入是长度与时序回放，prompt 使用固定 token ID，`ignore_eos` 保证按指定输出长度生成。

使用 `configs/bursts_4090.yaml --group threshold_compare` 可重跑四种突发结构；它会生成与内置 supplemental 文件相同的序列。

## Trace 结构

Azure：来源片段从第 1152 个请求起，共 1,200 个，前 60 个预热。基础 source scale 为 0.3；目标 scale 越大，时间间隔越小。

capacity_knee：40 个预热请求（输入128/输出32）；6 秒起，1,960 个正式请求按约10 req/s持续到达。
正式输入长度448–576、输出112–144，中心约512/128；到达间隔约90–110ms。
该10 req/s是前期容量标定后的探索性选择，并非事先独立提出的稳态容量证明。生成算法与冻结样本一并保留。

## 已验证结果与绘图

[当前主结果](reference/analysis/report.md)与[主图](reference/analysis/motivation.png)由保留的真实运行重新计算；没有重新执行推理。
结果显示：FCFS 在 Azure 临界负载出现 goodput 下跌与重算放大；Azure scale0.40偏好0.90，而capacity_knee偏好0.99。
这支持自适应准入的动机，尚不等于动态策略优于最优固定阈值。

```bash
# 不启动模型，校验保留结果的哈希并重建主表。
.venv/bin/python benchmarks/lyraserve_tail/motivation/experiment.py reference

# 在有 matplotlib 的环境加 --plots，生成 PNG/PDF。
.venv/bin/python benchmarks/lyraserve_tail/motivation/experiment.py reference --plots
.venv/bin/python benchmarks/lyraserve_tail/motivation/experiment.py analyze --output "$ROOT" --plots
```

推理环境需要 PyYAML、aiohttp 及本仓库 vLLM；绘图可选 matplotlib。
两份已完成结果目录保留：`benchmark_results/4090/motivation_20260920`（29次）和
`benchmark_results/4090/azure_s0p4_threshold_20260920`（4次），其中包含原突发实验的反例。
参考索引选择其中14次核心运行供主图使用，未将其他实验结果删除或伪装成未测。

## 无 GPU 检查

```bash
.venv/bin/python -m unittest discover -s benchmarks/lyraserve_tail/motivation/tests -v
```

测试包含默认 Trace 的逐字节一致性、反向执行顺序、参数变更、失败/缺失结果、严格续跑与历史指标回归。
在没有保留历史结果的新 checkout 中，历史数值回归这一项跳过；其余检查仍运行。
