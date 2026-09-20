# 保留的实验依据

`accepted_results.json` 索引14次核心运行：6点 Azure FCFS扫描、4次Azure阈值对照、4次capacity_knee阈值对照。
每项包含原始结果和执行记录的SHA256、输入Trace哈希及已验证指标。`experiment.py reference` 会重新校验并计算。

两份完整结果目录仍保留全部33次运行，包括原始burst_train、1.5x反例、2x和compact补充结果。
主图选取与当前两项motivation直接对应的14次运行，原始记录和完整旧报告仍可查看。

`exploration_summaries/` 保存五个早期探索目录的配置与紧凑数值报告，供追溯10 req/s标定等设计依据。
其中的原始路径是历史元数据；删除相应旧运行目录后，不作为新的运行输入。
清理记录见 `cleanup_manifest.json` 及完成后的 `cleanup_receipt.json`。
