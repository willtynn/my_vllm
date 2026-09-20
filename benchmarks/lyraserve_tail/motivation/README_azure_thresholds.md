# Azure 固定阈值对照入口

已合并到统一实验包，详见 [README.md](README.md)。
当前配置、Trace、回放与分析均位于本目录，不再从旧实验结果目录读取输入。

```bash
bash benchmarks/lyraserve_tail/motivation/run_all.sh \
  --output benchmark_results/4090/motivation_run_01 --group threshold_compare
```

此组同时对比 Azure scale0.40 和 capacity_knee。只测试 Azure 时，复制 `configs/4090.yaml`，
将 `motivation.threshold_compare.profiles` 改为 `[azure_s0p4]`，并使用新的输出目录。
