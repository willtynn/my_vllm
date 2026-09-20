# 阈值与重算扫描

主指标：计划到达起算的 TTFT≤2 秒 goodput；分母包含最后一个请求完成前的排空时间。
生成停顿为每请求最大非空 SSE 间隔的分布，不等同于已验证的逐 token ITL。

|Trace|阶段/轮次|方法|goodput req/s|达标/总数|TTFT p95 s|完成 req/s|抢占|R/U %|停顿 p95/p99 s|最长停顿 s|停顿>1s请求数|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|capacity|screen/screen|static80|3.178|138/384|6.515|8.842|0|0.00|0.186/0.186|0.186|0|
|capacity|screen/screen|static90|3.779|158/384|5.216|9.184|0|0.00|0.188/0.188|0.188|0|
|capacity|screen/screen|static95|4.434|182/384|4.456|9.355|0|0.00|0.189/0.189|0.189|0|
|capacity|screen/screen|static99|5.001|203/384|3.998|9.460|2|0.39|0.189/0.189|0.190|0|
|growth_mix|screen/screen|static80|2.667|283/384|6.203|3.619|0|0.00|0.155/0.155|0.155|0|
|growth_mix|screen/screen|static90|3.695|375/384|1.627|3.784|0|0.00|0.141/0.141|0.142|0|
|growth_mix|screen/screen|static95|3.782|384/384|0.097|3.782|0|0.00|0.115/0.115|0.115|0|
|growth_mix|screen/screen|static99|3.782|384/384|0.089|3.782|0|0.00|0.071/0.071|0.071|0|
|burst|screen/screen|static80|8.195|367/384|1.973|8.575|0|0.00|0.190/0.190|0.190|0|
|burst|screen/screen|static90|8.650|384/384|1.476|8.650|0|0.00|0.193/0.193|0.193|0|
|burst|screen/screen|static95|8.658|384/384|1.366|8.658|0|0.00|0.194/0.194|0.194|0|
|burst|screen/screen|static99|8.671|384/384|1.284|8.671|1|0.22|0.196/0.196|0.196|0|

## 接近最优的已测配置

以下为该轮已测方法中 goodput 距最好值不超过 5% 的集合。单次筛选不是统计显著性检验；
它也不等于连续参数空间的最优解。β 是虚拟队列消退系数，R/U 是实际重算比，两者不能互换。

- capacity / screen / screen: static99; R/U = 0.39%–0.39%。
- growth_mix / screen / screen: static90, static95, static99; R/U = 0.00%–0.00%。
- burst / screen / screen: static90, static95, static99; R/U = 0.00%–0.22%。

## 同一冻结 Trace 的所有方法合并比较

固定阈值与动态 β 必须放在一起比较，不能把仅在 β 扫描内接近最优的重算比称为整体最优。
如有同一方法的重复运行，以下按其 goodput 的算术均值比较；仍不代表统计显著性。

- capacity / screen: static99; R/U = 0.39%–0.39%。
- growth_mix / screen: static90, static95, static99; R/U = 0.00%–0.00%。
- burst / screen: static90, static95, static99; R/U = 0.00%–0.22%。
