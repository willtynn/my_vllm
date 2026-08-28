# LyraServe-Tail 方法定位说明

> 本文档是实现与实验阶段的**锚点**。所有代码机制、消融设计、实验图表、写作论证都必须能回溯到这里的定位。若某个机制无法对应到本文档的某条主张,它要么是多余的、要么说明定位需要修订——两种情况都要先在这里解决,再动代码或写作。
> 文档本身可修订,但每次修订必须记录原因(见文末"修订记录")。

---

## 0. 一句话定位

**在紧内存(KV-cache 硬约束)场景下,抢占是 tail-TPOT/TTLT 尾延迟的根因;LyraServe-Tail 用等待时间/已观察服务长度 Soft-Boost、逐请求重计算债务 D 与全局虚拟队列 Z 构造 DPP 动作,同时用逐请求 admission 避免超订、用 DPP 损失选择容量 victim,从而改善 TTFT 与 tail-TPOT/TTLT 的 Pareto 前沿。**

---

## 1. 问题与根因(要治的病)

### 1.1 场景约束
- **单卡 / 边缘 / 内存硬约束**:KV-cache 容量 `C` 是物理硬上限,`K(t) > C` 不可能发生(分配失败即抢占或 OOM)。这与大集群(内存宽裕)是不同地形。
- **KV 资源锁定(resource lock-in)**:会话一旦进入 running,KV 随生成单调增长,不可部分回收;抢占会丢弃全部已计算状态,需要完整 re-prefill。因此**抢占代价高且不可逆**。

### 1.2 根因链(必须精确,不可滑动)
```
KV 硬约束 + 内存超订
   └─→ 抢占(root cause)
          ├─→ 重计算浪费(recompute)   ← 主要且可度量的代价
          ├─→ KV locality 丢失
          ├─→ batch 组成被打乱
          └─→ 该请求完成被推后
                 └─→ tail-TPOT / tail-TTLT 恶化
```

**关键区分(写作与证明都不能混淆):**
- **根因 = 抢占**(要治理的对象)。
- **重计算量 = 抢占代价中最主要、最可测量的一种**。失效工作形成逐请求物理债务 `D_i`,其全局到达量同时更新 Z。
- 因此本方法不声称重计算是尾延迟的唯一原因;只把它作为全局 admission 负反馈的可测压力信号。

### 1.3 与原版 LyraServe 的核心 delta(相对自己前作)
- 原版:Lyapunov 虚拟队列错误地建模 **KV 容量硬约束**(用软约束工具管硬约束);其"容量违反时间平均有界"定理在物理上无意义,真正守约束的是隐藏在外的硬 admission gate。
- 本版:虚拟队列 Z 建模全局重算压力,并在 DPP 增益中放大对逐请求债务 `D_i` 的保护。硬 KV 约束仍由 allocate 失败路径保证;Z 不替代硬 admission 或 allocation guard。

---

## 2. 目标(优化什么)

### 2.1 目标框架:Pareto 前沿(已确定)
不追求单点最优,而是优化 **TTFT 与 tail-TPOT/TTLT 之间的 Pareto 前沿**:
- 用 admission target/margin 与 Z feedback gain 扫出一条 TTFT–tail 前沿;
- 主张:在任意给定 TTFT 水平下,本方法的 tail-TPOT/TTLT 都不劣于(且在关键区段优于)所有 baseline;反之亦然。
- **诚实承认 trade-off 存在**(TTFT 与 tail 在紧内存下对抗,不可同时无条件最优),赢在整条曲线而非某个点。

### 2.2 为什么 TTFT 与 tail 对抗(已由实验确认)
- **TTFT 尾** 主要由**准入排队**决定(admission 把请求压在门外 → 首 token 慢)。
- **tail-TPOT/TTLT** 主要由**抢占重计算**决定(抢占打断 decode → token 间大 stall + 完成推后)。
- **admission 是二者之间的旋钮**:收紧 = 牺牲 TTFT 换 tail;放松 = 反之。

### 2.3 指标口径(严格,避免测量陷阱)
| 指标 | 定义 | 抢占敏感性 | 在本方法中的角色 |
|---|---|---|---|
| P99 TTFT | 首 token 时间的 99 分位 | 对 **admission 排队**敏感 | 前沿的一条腿 |
| **P99 ITL / TBT** | 相邻 token 间隔的 99 分位 | 对**抢占 stall 极度敏感** | **核心尾指标** |
| P99 TTLT | 端到端完成时间 99 分位 | 对抢占敏感(完成推后) | 前沿的另一条腿 |
| Mean latency / Mean TPOT | 均值型 | **对抢占不敏感(被平均稀释)** | 仅作参考,**不作主指标** |

> **测量陷阱警告**:抢占的伤害是"单次大 stall",在**均值型 TPOT** 上会被摊薄。**消融与主结论必须看尾(P99 ITL / P99 TTLT),绝不能只看均值**。

---

## 3. 方法结构:两级防御

本方法是一个围绕**抢占**的两级防御体系,两级分别对应"避免抢占发生"与"抢占发生后控制伤害"。

### 3.1 第一级(主防线):抢占规避型准入 Admission
- **职责**:在门口用前瞻性 committed-ratio 判据避免内存超订,从源头**避免抢占发生**(治根因)。
- **硬约束守卫**:KV 硬容量由此守,不进 Lyapunov。
- **已验证价值**:紧 admission 下全程可低至个位数抢占;去掉 admission → 抢占激增、tail 灾难、吞吐零收益(纯浪费)。
- **实现要点**:per-request footprint 判据(大请求可延迟、后续短请求仍可进),跳过而非阻塞(消除 waiting 队列 HoL)。
- **已修复,待重测**:已删除全局黏滞 bool 闸,改为纯 per-request `committed_ratio ≤ target + margin` 判据;原 `pressure_hysteresis` 参数更名为 `admission_margin`,避免误称为迟滞控制。

### 3.2 第二级(稳定器):DPP service 与 Cost Victim
- **职责**:admission 挡不住、抢占仍然发生时,优先偿还已经产生的逐请求重计算债务,并降低下一次被迫抢占造成的 DPP 损失。
- **状态**:`D_i` 是请求 i 尚未偿还的物理重计算债务;`Z(t) = [Z(t) + A(t) − η · P(t)]^+`,其中 `A(t)` 是新产生的债务,`P(t)` 是有效进展。
- **服务动作**:每 token DPP 增益为 `V·U_i + D_i·(1+g_Z·min(Z/C_tokens,1))`,其中 `U_i` 来自等待时间/已观察服务长度 Soft-Boost。增益越大越优先。
- **容量动作**:allocate 失败时,选择“DPP 损失 / 可释放 block”最小的请求作为 victim;`no_cost_victim` 消融恢复原生 LIFO。
- **admission 动作**:保持纯逐请求 `committed_ratio ≤ target_ratio + admission_margin` 判据,不把 Z 重复注入 admission。

### 3.3 虚拟队列的角色
- **不用于**:建模 KV 硬约束(那是 allocation/admission 硬机制的职责),也不作为所有请求相同的可消去加法常数。
- **用于**:把全局重算收支映射为对逐请求债务保护的有界放大系数。
- **稳定性命题(待证)**:在有界假设下,`Z(t)` 均值有界意味着长期失效工作到达率不超过 `η ×` 有效进展率。

---

## 4. 核心主张清单(每条都要有对应证据)

| 编号 | 主张 | 证据类型 | 状态 |
|---|---|---|---|
| C1 | 紧内存下抢占是 tail-TPOT/TTLT 的根因 | A/B(有 vs 无 admission)+ 固定负载扫 admission 松紧(切断高负载共因) | A/B 已有;固定负载扫描待做 |
| C2 | 重计算是抢占伤害的主导可测成分 | per-request 延迟成分堆叠分解($T^{queue}/T^{useful}/T^{recompute}/T^{wait}$) | 待做(需埋点) |
| C3 | admission 是主防线,单独即可大幅改善 tail(以 TTFT 排队为代价) | A/B + Pareto 前沿两端点 | 部分已有 |
| C4 | Z 在"admission 挡不住的残余抢占"场景下增强对请求债务的服务与 victim 保护 | `no_z` 消融 + Z(t) 时间序列 | 当前 Full 待重测 |
| C5 | 本方法的 TTFT–tail Pareto 前沿 dominate 所有 baseline | 扫旋钮画前沿,逐 baseline 对比 | 待做 |
| C6 | (可选)债务队列稳定性可证 | 理论 | 视路线赌注决定 |

---

## 5. 实验设计规范

### 5.1 必做实验矩阵
1. **Pareto 前沿(主结果)**:固定模型+workload,扫 admission 松紧(target_ratio / admission_margin)为旋钮,每个点报 (P99 TTFT, P99 ITL, P99 TTLT) 三坐标,画前沿;叠加所有 baseline 的前沿。
2. **负载扫描**:对多个 ρ(如 0.85/0.90/0.95/0.99)重复,展示 admission/Z 的价值随负载变化。
3. **根因隔离(C1)**:**固定负载**下单独扫 admission 松紧,画"总重算 token vs P99 tail"——同负载下抢占越多 tail 越差,切断"高负载共因"反驳。
4. **延迟成分分解(C2)**:尾部请求的 $T^{queue}/T^{useful}/T^{recompute}/T^{wait}$ 堆叠图;验证 recompute 层在尾部鼓起、中位数近零。同时暴露 locality/batch 伤害的残余份额。
5. **Z(t) 时间序列(C4/稳定性)**:按 step 输出 `Z(t)` 与抢占事件;展示 `no_z` 与 Full 的对比。
6. **最小消融矩阵**:`Full / no_admission / no_z`,**在能逼出残余抢占的 workload 上**、**看尾指标**。

### 5.2 Workload 要求(关键)
- **必须包含能逼出残余抢占的场景**:bursty 到达(如 Azure trace 真实时间戳)、long-decode-lockin、高 ρ。admission 能挡光的温和 workload 无法检验第二级防线(见 §6)。
- 至少覆盖:短对话主导、长输入主导、长输出主导、reasoning/chat 混合。
- 关闭 prefix caching 做受控研究(与当前一致);也可另跑开启版本证明 composability。

### 5.3 统计规范
- **所有尾结论 ≥ 5 次冷启动重复 + 置信区间**。P99 单次方差大,n=1 只能定性看趋势、不能进主结论。
- 消融"无变化"的判定:必须是**多次重复下两配置尾指标分布显著重叠**,而非单次点估计相等。

---

## 6. 消融结论与方法收敛

### 6.1 五次冷启动结果
在 4-long/12-request burst、`target_ratio=0.95` 的受控轨迹上,Full 的 P99 TTLT 为 `17.56±0.62s`,重算放大率 `1.84±0.06×`。`no_z` 分别退化到 `46.35±3.59s` 和 `28.04±4.31×`;`no_admission` 退化到 `47.86±1.80s` 和 `22.15±1.30×`。Z 与 admission 均有稳定、数量级明确的贡献。

### 6.2 DPP 组件回归要求
- `no_d`、`no_cost_victim` 与 `no_boost` 保留为一等消融,用于分别验证请求债务、容量动作和尾目标项。
- `naive_boost` 与 `greedy` 保留为压力信号对照;历史上二者曾触发 thrashing,必须持续跑高负载回归。
- D 与 Cost Victim 恢复后,旧实验结论不再直接代表当前 Full;所有主图必须用当前实现重新生成。

### 6.3 当前 Full
Full = **DPP Soft-Boost 服务动作 + 逐请求重计算债务 D + 全局 Z 压力 + per-request committed-ratio admission + DPP Cost Victim**。Boost 只使用已观察服务量,不读取未来输出长度。

> **纪律**:D、Z 或 Cost Victim 若在多 workload 上不能稳定改善 Pareto 前沿,按对应消融证据收缩动作集合,不靠命名保留无效组件。

---

## 7. 与 baseline 的差异化(统一对比轴:"如何避免抢占")

| 方法 | 对抢占的态度 | admission / 控制 | 信号 | 适用地形 |
|---|---|---|---|---|
| FCFS (vLLM) | 反应式,不管 | 无 | 无 | — |
| SJF (oracle) | 预测排序,无前置保护 | 无 | 已知总长度 | 预测方法参照 |
| A1/A2/A3 | 前置避免,共享 committed-ratio admission | 有(per-request) | 瞬时利用率 / 瞬时债务 / EMA 利用率 | 信号轴对照 |
| CONCUR-style AIMD | 用并发窗口限制活跃请求数 | AIMD window | KV 利用率 | 机制轴对照 |
| 反应式抢占 | 抢占发生后降低 victim 损失 | 无 | 最低 KV 占用 victim | 机制轴对照 |
| **LyraServe-Tail** | **避免发生 + 残余抢占后自适应收紧准入** | **有(per-request)** | **债务虚拟队列 Z** | **单卡/边缘(内存硬约束)** |

- A1/A2/A3 与本方法仅切换 admission 压力信号,用于隔离债务积分信号的价值。
- SRPT、LAS 和非忠实的本地 Boost 近似不再作为 baseline;UniBoost 仅在 related work 中讨论,除非后续完成忠实实现。

---

## 8. 定位的赌注选择(押机制 vs 押理论)

- **押机制(低风险)**:卖点 = per-request admission + DPP service/victim 闭环;动作与债务守恒可直接做消融。
- **押理论(高风险高回报)**:额外证明债务虚拟队列与 DPP 动作的重算率稳定性。风险是 M/G/k+admission 证明难,证不干净会伤全局信任。
- **建议**:先押机制保证可投;理论作支柱/加餐,时间允许再升级为主定理。

---

## 9. 一致性检查表(每次改代码或写作前自查)

- [ ] 这个机制能对应到 §3 的哪一级防线 / 哪个反馈出口?不能对应 → 删或改定位。
- [ ] 这个主张在 §4 清单里有编号和证据吗?没有 → 补证据或删主张。
- [ ] 我看的是尾指标(P99 ITL/TTLT)还是均值?均值不作主结论(§2.3)。
- [ ] 因果表述是否守住"抢占是根因、重算是全局可测压力"这条线?(§1.2)
- [ ] Z 是否只作为 DPP 中请求债务保护的有界压力项,没有越位建模硬 KV 约束?(§3.3)
- [ ] 结论是否 ≥5 次重复 + 置信区间?(§5.3)
- [ ] baseline 是否与被测维度构成公平对照,且实现与命名一致?(§7)

---

## 修订记录

| 日期 | 修订内容 | 原因 |
|---|---|---|
| (初版) | 建立定位 | 从"KV 容量 Lyapunov(错位)"迁移到"抢占根因 + debt 抓手 + Pareto 前沿"的完整定位 |
| 2026-08-26 | 修复 Z 公共常数、黏滞 admission 闸与非忠实 UniBoost 命名 | 代码审查发现三者分别导致 Z 排序出口无效、短请求误阻塞和 baseline 不公平 |
| 2026-08-26 | 方法收敛为 admission + Z,删除 D、Cost Victim 与 Full 内 Boost | 五次冷启动消融显示 Z/admission 强正贡献,D/Cost Victim 负贡献,Boost 边际贡献不显著 |
| 2026-08-27 | baseline 收敛为 A1/A2/A3、AIMD、反应式抢占、FCFS 与 SJF | 删除机制不公平或不忠实的 SRPT/LAS/Boost 近似,补齐信号轴和控制轴正面对照 |
| 2026-08-27 | 恢复 Full 内基于等待时间/已观察长度的量化 Soft-Boost | 同配置结果回归分析发现 FCFS 版本出现严重排队与尾延迟退化;按历史公式恢复并保留 D/Cost Victim 删除状态 |
| 2026-08-27 | Full 对齐为完整 DPP 动作,恢复逐请求 D 与 Cost Victim | 以参考 Full 为实现基线,统一 service、admission、victim 和债务守恒口径 |
