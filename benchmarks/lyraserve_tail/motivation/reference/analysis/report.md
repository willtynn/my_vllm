# Motivation 实验结果

Retained historical runs; no inference executed during analysis。完成 14/14 次运行。

主指标：计划到达起算 TTFT≤2 秒的 goodput；分母包含排空。
下表为各轮指标的算术均值，范围为最小–最大值，不是置信区间。生成间隔为非空 SSE 事件间隔。

|组|Trace|方法|次数|Goodput req/s（范围）|达标率 %|TTFT p95 s|E2E p95 s|生成间隔 p99 s|R/U %|抢占|完成 req/s|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|load_scan|azure_s0p3|fcfs|1|1.3958 (1.3958–1.3958)|100.00|0.423|12.309|0.221|0.00|0|1.3958|
|load_scan|azure_s0p32|fcfs|1|1.4876 (1.4876–1.4876)|100.00|0.429|12.591|0.221|0.00|0|1.4876|
|load_scan|azure_s0p34|fcfs|1|1.5792 (1.5792–1.5792)|100.00|0.467|13.421|0.222|1.14|14|1.5792|
|load_scan|azure_s0p36|fcfs|1|1.6385 (1.6385–1.6385)|98.07|0.635|15.001|0.258|5.65|56|1.6707|
|load_scan|azure_s0p38|fcfs|1|1.6924 (1.6924–1.6924)|96.05|1.638|15.484|0.421|6.54|85|1.7620|
|load_scan|azure_s0p4|fcfs|1|0.6762 (0.6762–0.6762)|36.49|24.888|42.348|1.220|86.88|831|1.8531|
|threshold_compare|azure_s0p4|static90|2|1.7320 (1.7295–1.7344)|93.46|2.234|15.050|0.229|2.04|7|1.8531|
|threshold_compare|azure_s0p4|static99|2|1.3939 (1.2777–1.5101)|75.22|14.284|28.222|0.513|30.06|258.5|1.8531|
|threshold_compare|capacity_knee|static90|2|4.8499 (4.7953–4.9045)|50.05|4.252|9.500|0.195|0.12|2.5|9.6899|
|threshold_compare|capacity_knee|static99|2|9.8394 (9.8191–9.8597)|99.97|0.783|6.527|0.193|0.87|21.5|9.8419|

## 每次运行

|组|Trace|轮次|方法|达标/计量请求|Goodput req/s|TTFT p95 s|重算 token|抢占|
|---|---|---:|---|---:|---:|---:|---:|---:|
|load_scan|azure_s0p3|1|fcfs|1140/1140|1.3958|0.423|0|0|
|load_scan|azure_s0p32|1|fcfs|1140/1140|1.4876|0.429|0|0|
|load_scan|azure_s0p34|1|fcfs|1140/1140|1.5792|0.467|19137|14|
|load_scan|azure_s0p36|1|fcfs|1118/1140|1.6385|0.635|94594|56|
|load_scan|azure_s0p38|1|fcfs|1095/1140|1.6924|1.638|109789|85|
|load_scan|azure_s0p4|1|fcfs|416/1140|0.6762|24.888|1462313|831|
|threshold_compare|capacity_knee|1|static90|970/1960|4.7953|4.239|1708|3|
|threshold_compare|capacity_knee|1|static99|1959/1960|9.8191|1.186|18057|36|
|threshold_compare|capacity_knee|2|static90|992/1960|4.9045|4.265|1193|2|
|threshold_compare|capacity_knee|2|static99|1960/1960|9.8597|0.380|3649|7|
|threshold_compare|azure_s0p4|1|static90|1067/1140|1.7344|2.213|34273|7|
|threshold_compare|azure_s0p4|1|static99|786/1140|1.2777|18.686|658205|340|
|threshold_compare|azure_s0p4|2|static99|929/1140|1.5101|9.882|353903|177|
|threshold_compare|azure_s0p4|2|static90|1064/1140|1.7295|2.255|34272|7|

服务端计数器按计量时间取差，可能包含仍在执行的预热请求。不同 Trace 下的阈值排序反转支持自适应的动机，但不能单独证明动态方法更好，也没有确定连续参数空间的最优阈值。
