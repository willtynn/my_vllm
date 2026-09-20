# 阈值与重算扫描

主指标：计划到达起算的 TTFT≤2 秒 goodput；分母包含最后一个请求完成前的排空时间。
生成停顿为每请求最大非空 SSE 间隔的分布，不等同于已验证的逐 token ITL。

|Trace|阶段/轮次|方法|goodput req/s|达标/总数|TTFT p95 s|完成 req/s|抢占|R/U %|停顿 p95/p99 s|最长停顿 s|停顿>1s请求数|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|growth_pressure|screen/screen|static80|1.563|154/384|23.022|3.898|7|1.46|0.188/6.992|10.276|7|
|growth_pressure|screen/screen|static90|1.790|167/384|12.725|4.115|11|1.68|0.192/11.616|12.531|11|
|growth_pressure|screen/screen|static95|1.899|172/384|13.013|4.240|20|3.31|0.188/5.989|8.046|13|
|growth_pressure|screen/screen|static99|1.982|179/384|13.778|4.252|64|10.17|0.815/4.862|6.094|15|
|cohort_burst|screen/beta|full_beta005|1.851|76/384|9.793|9.354|19|4.48|0.193/1.760|2.630|12|
|cohort_burst|screen/beta|full_beta010|1.816|75/384|9.504|9.297|26|6.13|0.527/1.898|2.628|15|
|cohort_burst|screen/beta|full_beta020|1.865|76/384|9.525|9.424|27|6.33|0.664/1.876|2.630|14|
|cohort_burst|screen/beta|full_beta040|1.815|74/384|9.471|9.417|27|6.32|0.812/2.043|2.496|18|
|cohort_burst|screen/screen|static80|1.459|59/384|11.080|9.494|0|0.00|0.193/0.193|0.193|0|
|cohort_burst|screen/screen|static90|2.014|82/384|9.304|9.431|12|2.89|0.194/0.523|1.438|2|
|cohort_burst|screen/screen|static95|1.912|78/384|9.549|9.413|27|6.34|0.481/1.851|2.475|14|
|cohort_burst|screen/screen|static99|1.777|72/384|10.831|9.477|48|10.78|1.157/2.754|3.019|21|
|cohort_burst|validation/validation|static90|0.405|82/1960|29.604|9.678|69|3.33|0.195/0.741|1.437|2|
|cohort_burst|validation/validation|static99|0.351|72/1960|32.268|9.550|233|10.35|1.615/2.759|3.117|144|

## 接近最优的已测配置

以下为该轮已测方法中 goodput 距最好值不超过 5% 的集合。单次筛选不是统计显著性检验；
它也不等于连续参数空间的最优解。β 是虚拟队列消退系数，R/U 是实际重算比，两者不能互换。

- growth_pressure / screen / screen: static95, static99; R/U = 3.31%–10.17%。
- cohort_burst / screen / beta: full_beta005, full_beta010, full_beta020, full_beta040; R/U = 4.48%–6.33%。
- cohort_burst / screen / screen: static90; R/U = 2.89%–2.89%。
- cohort_burst / validation / validation: static90; R/U = 3.33%–3.33%。

## 同一冻结 Trace 的所有方法合并比较

固定阈值与动态 β 必须放在一起比较，不能把仅在 β 扫描内接近最优的重算比称为整体最优。
如有同一方法的重复运行，以下按其 goodput 的算术均值比较；仍不代表统计显著性。

- growth_pressure / screen: static95, static99; R/U = 3.31%–10.17%。
- cohort_burst / screen: static90; R/U = 2.89%–2.89%。
- cohort_burst / validation: static90; R/U = 3.33%–3.33%。
