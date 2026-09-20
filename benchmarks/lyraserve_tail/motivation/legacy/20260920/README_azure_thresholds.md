# Azure scale 0.40 固定阈值对照

比较同一冻结 Azure Trace 下固定准入阈值 0.90 与 0.99。默认各运行两次，第二次反转顺序。
`run_azure_thresholds.py` 从已有 motivation suite 复制 Trace 与模型配置，只修改 treatments；
保留原始请求 ID、长度、到达时间及预热标记，并校验 SHA256。

默认输入包含 1,200 个请求，前 60 个预热，最后到达约在 633.837 秒。
主指标为计划到达起算 TTFT≤2 秒的 goodput，分母含排空；同时报告生成停顿、完成速率与重算量。

在 alias 的 `/home/jacazjx/my_vllm` 下运行：

```bash
ROOT=benchmark_results/4090/azure_s0p4_threshold_20260920

# 核对将要运行的参数，不加载模型。
.venv/bin/python benchmarks/lyraserve_tail/motivation/run_azure_thresholds.py \
  --source-suite benchmark_results/4090/motivation_20260920/azure/suite.json \
  --profile azure_s0p4 --thresholds 0.90 0.99 --repeats 2 \
  --root "$ROOT" --dry-run

# GPU 0 与端口 8025 空闲时执行。已有完整结果会跳过。
flock -n "$ROOT/gpu.lock" \
  .venv/bin/python -u benchmarks/lyraserve_tail/motivation/run_azure_thresholds.py \
  --source-suite benchmark_results/4090/motivation_20260920/azure/suite.json \
  --profile azure_s0p4 --thresholds 0.90 0.99 --repeats 2 --root "$ROOT"

# 完整的四次实验结束后分析；该步骤不需要 GPU。
.venv/bin/python benchmarks/lyraserve_tail/motivation/analyze_azure_thresholds.py \
  --root "$ROOT"
```

重新运行推理请修改 `ROOT`。更改阈值、重复次数或输入时也必须使用新目录。
runner 支持 `--prepare-only`、`--replay-timeout-s`（默认 1800 秒）。
配置继承自 `--source-suite` 的 config；模型、KV 容量、token budget、GPU 及端口保持一致。
文件锁只协调使用同一锁路径的进程，运行前需确认没有其他 GPU 实验。

绘图需要 matplotlib。在安装了 matplotlib 的环境中，分析命令加 `--plots`，生成 PNG 与 PDF。
`analysis/comparison.json` 保存所有运行、同一到达请求分组、逐请求配对及指标定义；
`analysis/固定阈值对照.md` 是表格报告。FCFS 为旧 suite 的历史结果，明确标注为历史参考。

runner 会核对实际四份结果、请求成功、请求与输入完全对应、模型与回放配置相同、运行源码指纹相同；
另检查历史 FCFS 的输入、配置与源码一致。恢复运行不覆盖已完成的原始 JSON。
计量时间内的服务端累计计数器可能包含仍在执行的预热请求；
生成停顿是非空 SSE 间隔，未将其等同于逐 token ITL。
