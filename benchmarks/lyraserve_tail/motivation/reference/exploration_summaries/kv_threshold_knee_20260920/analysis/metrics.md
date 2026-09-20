# 阈值与重算扫描

主指标：计划到达起算的 TTFT≤2 秒 goodput；分母包含最后一个请求完成前的排空时间。
生成停顿为每请求最大非空 SSE 间隔的分布，不等同于已验证的逐 token ITL。

|Trace|阶段/轮次|方法|goodput req/s|达标/总数|TTFT p95 s|完成 req/s|抢占|R/U %|停顿 p95/p99 s|最长停顿 s|停顿>1s请求数|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|capacity_knee|validation/validation|static90|4.817|974/1960|4.161|9.694|2|0.09|0.192/0.194|0.404|0|
|capacity_knee|validation/validation|static95|8.899|1791/1960|2.239|9.739|14|0.62|0.193/0.194|0.923|0|
|capacity_knee|validation/validation|static99|9.860|1960/1960|0.389|9.860|9|0.34|0.189/0.189|0.269|0|

## 接近最优的已测配置

以下为该轮已测方法中 goodput 距最好值不超过 5% 的集合。单次筛选不是统计显著性检验；
它也不等于连续参数空间的最优解。β 是虚拟队列消退系数，R/U 是实际重算比，两者不能互换。

- capacity_knee / validation / validation: static99; R/U = 0.34%–0.34%。

## 同一冻结 Trace 的所有方法合并比较

固定阈值与动态 β 必须放在一起比较，不能把仅在 β 扫描内接近最优的重算比称为整体最优。
如有同一方法的重复运行，以下按其 goodput 的算术均值比较；仍不代表统计显著性。

- capacity_knee / validation: static99; R/U = 0.34%–0.34%。
