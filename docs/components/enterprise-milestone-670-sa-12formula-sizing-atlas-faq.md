# 🏆 第 670 篇重大里程碑：Cloud & AI 解决方案架构师（SA）“12 大黄金手算公式”速查圣经与 30 分钟立项 BoM/TCO 推演沙盘（统合 `#623–#670` 48 轮核心精华）

> **Language / 语言**: **简体中文** | [English](./enterprise-milestone-670-sa-12formula-sizing-atlas-faq.en.md)  
> **所属架构层**: L0–L9 全栈架构决策总纲 · 第 670 篇里程碑（统合全库 **672 篇双语架构指南**、**283 套交互式 H5 精读页**、**1,333 套容量计算器与 7-Card 评测卡**）  
> **配套工具**: [📱 交互式 H5 精读沙盘 (`milestone-670-sa-12formula-sizing-atlas-lab.html`)](../h5/milestone-670-sa-12formula-sizing-atlas-lab.html) · [🧮 HTML 交互容量计算器](../reports/enterprise-milestone-670-sa-12formula-sizing-atlas.html) · [🃏 7-Card 4:5 视觉评测报告](../reports/enterprise-milestone-670-sa-12formula-sizing-atlas-cards.html) · [🐍 可复核 Python 模型 (`run.py`)](../../experiments/enterprise_milestone_670_sa_12formula_sizing_atlas/run.py)

![Cloud & AI SA 12大黄金手算公式与30分钟立项沙盘总览图](../../assets/svg/enterprise-milestone-670-sa-12formula-sizing-atlas-faq-summary.svg)

---

## 1. 核心结论卡片（3 分钟看懂为什么 12 条公式能砍掉 71.4% 冗余 GPU 与 $702 万 TCO）

在企业大模型平台立项、标书评审与架构答辩现场，**Cloud & AI Solution Architect（解决方案架构师）** 最核心的竞争力不是背诵底层源码，而是**在白板前用 30 分钟、12 条黄金手算公式，从客户的业务并发（QPS / TPM / 上下文分布 / SLA）一路精确推演出所需的 GPU 卡数、并行切分拓扑（TP/PP/DP/EP/USP）、PD 分离配比、智算网络端口/光模块 BoM、云端 PTU vs. 自建拐点以及机房供电/液冷底座**。

| 立项方案对比（基准负载：`60 QPS` 企业旗舰混合流量 = `45 QPS` 16K RAG + `10 QPS` 128K 长文 + `5 QPS` CUA，`58.6M TPM`） | 所需 H200 卡数 | P99 首字延迟 (`TTFT`) | P99 单字延迟 (`TPOT`) | 集群有效吞吐率 (`Goodput`) | 3 年总拥有成本 (`3-Yr TCO`) | 架构师评审结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **方案 A：传统硬件厂商粗放堆卡方案**（BF16 混部 `TP=8`、无 PD 分离、无 2D USP、无 Prefix Cache） | `112× H200` (14 台) | `14.80 s` ❌ | `68.5 ms` ❌ | `41.2%` | **`$8,960,000`** | ❌ **长文阻塞 + 算力浪费**，多买 `80` 张卡仍无法达标 |
| **方案 B：100% 公有云 Serverless PAYGO API**（零自建运维，全量按 Token 计费） | `0`（云端托管） | `4.20 s` ❌ | `34.0 ms` ⚠️ | `78.5%` | **`$7,420,000`** | ❌ **高水位账单失控**：`58.6M TPM` 越过盈亏线 `2.1×` |
| **方案 C：公有云 PTU 保底 (`38 QPS`) + PAYGO 弹性削峰 (`22 QPS`)** | `56× H200` 等效 | `2.15 s` ✅ | `24.0 ms` ✅ | `91.4%` | **`$4,180,000`** | ⚠️ **免运维稳妥方案**：适合无自建 RDMA/K8s 团队的金融/政企 |
| **方案 D：SA 12 公式全栈寻优蓝图（`FP8 PD 2P:2D + 2D USP + 70% Prefix + Spot Prefill + L2A 液冷`）** | **`32× H200` (4 台)** | **`1.18 s` ✅ (`快 12.54×`)** | **`14.6 ms` ✅ (`快 4.69×`)** | **`98.6%`** | **`$1,940,000`** | ✅ **首选立项标杆**：省卡 **`71.4%`**，3 年立省 **`$7,020,000` (`4.62×`)** |

---

## 2. Cloud & AI 架构师必背“12 大黄金手算公式”全景速查表（四大核心域）

### 域 I：GPU 容量三道水位线算卡（F01–F03：放得下、跑得快、首字不超时）

1. **公式 F01 —— 第一道水位线（显存容量水位线：权重 + KV Cache + 激活预留）**：
   $$\text{VRAM}_{\text{total}} = W_{\text{model}} + B_{\text{conc}} \cdot S_{\text{seq}} \cdot \text{KV}_{\text{byte/tok}} + \text{VRAM}_{\text{act+sys}} \le 0.90 \cdot N_{\text{GPU}} \cdot \text{VRAM}_{\text{GPU}}$$
   - **架构师速查锚点（70B/671B 单 Token KV 显存）**：
     - 传统 `MHA` (80 层, $H_{kv}=64$, BF16)：**`327,680 B/tok` (`~320 KB/tok`)**；
     - `Llama-3.1-70B GQA` (80 层, $H_{kv}=8$)：BF16 为 **`131,072 B/tok` (`128 KB/tok`)**，开启 **FP8 KV** 降至 **`65,536 B/tok` (`64 KB/tok`)**；
     - `DeepSeek-V3/R1 671B MLA` (61 层, $d_c+d_R=576$)：BF16 为 **`70,272 B/tok` (`68.6 KB/tok`)**，开启 **FP8 MLA KV** 仅 **`35,136 B/tok` (`34.3 KB/tok`)**。
2. **公式 F02 —— 第二道水位线（HBM 显存带宽决定的最低单字生成延迟 `TPOT`）**：
   $$\text{TPOT}_{\min} = \frac{W_{\text{active}} + B_{\text{batch}} \cdot S_{\text{ctx}} \cdot \text{KV}_{\text{byte/tok}}}{\eta_{\text{HBM}} \cdot \text{TP} \cdot \text{BW}_{\text{HBM}}} + T_{\text{comm}}(\text{TP/EP})$$
   - **架构师速查锚点**：Decode 阶段算术强度仅 `1–4 FLOPs/Byte`，完全受限于 HBM 带宽（H200 为 `4.8 TB/s`，有效利用率 $\eta_{\text{HBM}} \approx 0.72$）。`DeepSeek-671B FP8` 单 Token 仅激活 `37B` 参数（`37 GB`），在单机 `8× H200` 上即可跑出 **`14.6 ms` P99 TPOT**。
3. **公式 F03 —— 第三道水位线（Prefill 算力水位与 `128K–1M` 二维混合序列并行 `2D USP` 首字延迟）**：
   $$\text{TTFT}(S) = \frac{2 \cdot P_{\text{active}} \cdot S_{\text{eff}} + 2 \cdot L \cdot d_{\text{model}} \cdot S_{\text{eff}}^2}{\eta_{\text{MFU}} \cdot N_{\text{prefill}} \cdot \text{FLOPS}_{\text{GPU}}} + T_{\text{AllToAll}}(\text{Ulysses}) + T_{\text{Overlap}}(\text{ZigZag-Ring})$$
   - **架构师速查锚点**：当 $S \ge 128\text{K}$ 时二次方注意力占主导，且 GQA 模型（$H_{kv}=8$）跨机 `Ulysses > 8` 会触发 KV 头被迫复制。采用 **机内 NVLink `Ulysses=8` × 跨机 RDMA `ZigZag-Ring=4`** 可将 `256K TTFT` 从 `28.40s` 压至 **`1.85s`（提速 `15.35×`）** 且零 KV 复制（详见 `#669`）。

---

### 域 II：推理加速、PD 分离与投机/缓存经济（F04–F06）

4. **公式 F04 —— PD 分离（Prefill-Decode Disaggregation）跨机 KV 传输带宽与配比公式**：
   $$\text{BW}_{\text{KV,RDMA}} = \lambda_{\text{QPS}} \cdot (1 - \alpha_{\text{prefix}}) \cdot S_{\text{in}} \cdot \text{KV}_{\text{byte/tok}}, \quad \frac{N_P}{N_D} = \frac{\lambda_{\text{QPS}} \cdot T_{\text{prefill}}(S_{\text{eff}})}{\lambda_{\text{QPS}} \cdot O_{\text{out}} \cdot \text{TPOT}_{\text{target}} / B_{\text{decode}}}$$
   - **架构师选型铁律**：`<= 8 卡` 或短上下文 `< 2K` 或无 RDMA 网络时，坚持 **混部 + Chunked Prefill**；一旦同时满足 **集群 `>= 16 卡`、Prompt `>= 4K`、输入输出比 `I:O >= 8:1`、严苛 `P99 TPOT <= 25ms`**，立即切换 **PD 分离 + FP8 KV RDMA 传输**（消除 `640ms` 尾延迟毛刺，详见 `#297`、`#623`）。
5. **公式 F05 —— 投机解码（Speculative Decoding / DeepSeek MTP）有效加速比与批大小盈亏拐点**：
   $$\text{Speedup}_{\text{MTP}} = \frac{1 + \sum_{i=1}^k \alpha^i}{1 + c_{\text{verify}}(k, B_{\text{batch}})}, \quad \text{生效区间：} B_{\text{batch}} \le B_{\text{ridge}} \approx 32\text{–}48$$
   - **架构师速查锚点**：在中小并发（$B \le 24$）下开启 `MTP (k=2, \alpha=0.82)` 可白拿 **`1.78×`** Decode 提速；当高并发 $B > 48$ 进入算力受限区时必须配置动态网关自动旁路 MTP（详见 `#626`、`#644`）。
6. **公式 F06 —— Prefix Caching 有效计算长度与知识图谱 `LazyGraphRAG` 路由成本公式**：
   $$S_{\text{eff}} = (1 - \alpha_{\text{cache}}) \cdot S_{\text{shared}} + S_{\text{user}}, \quad C_{\text{index}}(\text{LazyGraphRAG}) = 0.0089 \cdot C_{\text{index}}(\text{Full GraphRAG})$$
   - **架构师速查锚点**：通过一致性哈希前缀亲和路由（Prefix-Affinity Gateway）将共享 System Prompt/文档缓存命中率提升至 `70%`，直接砍掉 `58%` Prefill 算力；结合 `82% Hybrid Vector + 18% LazyGraphRAG` 路由，将千万文档建库成本从 `$18,000` 压至 **`$160`（省 `99.1%`）**（详见 `#663`）。

---

### 域 III：智算高速网络（NVLink / IB / RoCEv2）与集合通信（F07–F09）

7. **公式 F07 —— 集合通信算法带宽（`algbw`）与物理总线带宽（`busbw`）精确换算**：
   $$\text{busbw}_{\text{AllReduce}} = \text{algbw} \cdot \frac{2(N-1)}{N}, \quad \text{busbw}_{\text{AllToAll / ReduceScatter / AllGather}} = \text{algbw} \cdot \frac{N-1}{N}$$
   - **架构师速查锚点**：在 $N=8$ 卡机内，TP 的 `AllReduce` 换算系数为 **`1.75×`**，而 `DeepSpeed-Ulysses` 与 MoE `EP` 的 `AllToAll` 换算系数为 **`0.875×`**——千万不要把 `nccl-tests` 的 `AllReduce busbw` 直接当成 `AllToAll` 吞吐（详见 `#625`、`#633`）。
8. **公式 F08 —— Scale-Up（NVLink）vs. Scale-Out（IB / RoCEv2）MoE 专家并行 `EP` 通信延迟**：
   $$T_{\text{EP}} = 2 \cdot \left(L_{\text{fabric}} + \frac{B_{\text{tok}} \cdot K_{\text{top}} \cdot H_{\text{dim}} \cdot b_{\text{quant}}}{\text{BW}_{\text{net}} \cdot \eta_{\text{PFC/ECN}}}\right)$$
   - **架构师速查锚点**：机内 NVSwitch 提供 `900 GB/s` 双向带宽与 `~1.2 μs` 延迟；跨机 400G RoCEv2/IB 单卡提供 `50 GB/s` 带宽。RoCEv2 必须配置 **GPUDirect RDMA + 动态 ECN 水位 + PFC 死锁看门狗 + 轨道优化（Rail-Optimized）**，否则微突发导致的丢包重传会让 MoE EP 尾延迟暴涨 `4.5×`（详见 `#624`、`#641`）。
9. **公式 F09 —— 轨道优化（Rail-Optimized）两层 Leaf-Spine 交换机端口与光模块 BoM 配比**：
   $$P_{\text{leaf,total}} = 2 \cdot N_{\text{GPU}} \text{（1:1 无阻塞）}, \quad N_{\text{optics}} = 2 \cdot N_{\text{GPU}} \text{（柜内 DAC/AOC）} + 2 \cdot N_{\text{GPU}} \text{（跨柜 DR4/FR4 光模块）}$$
   - **架构师速查锚点**：采用 `64 端口 400G/800G` 交换机建设 `1,024 卡` 集群时，Rail-Optimized 拓扑允许机柜内通过低成本 DAC 铜缆直连同轨 Leaf，相比传统跨柜全光 Fat-Tree 节省 **`38%`** 高价光模块与光纤布线成本（详见 `#641`）。

---

### 域 IV：TPM/TPS 换算、利特尔法则、云 PTU 拐点与高密机房底座（F10–F12）

10. **公式 F10 —— 利特尔法则（Little's Law）在途并发槽位与集群 `TPM ↔ GPU` 精确折算**：
    $$L_{\text{conc}} = \lambda_{\text{QPS}} \cdot W_{\text{E2EL}} = \lambda_{\text{QPS}} \cdot \left(\text{TTFT} + O_{\text{out}} \cdot \text{TPOT}\right), \quad \text{TPM}_{\text{cluster}} = 60 \cdot \lambda_{\text{QPS}} \cdot (S_{\text{in}} + O_{\text{out}})$$
    - **架构师速查锚点**：本案 `60 QPS` 混合负载平均输入 `15,767 tok`、输出 `510 tok`，折合集群总吞吐 **`58.6M TPM` (`976.7K TPS`)**；在寻优后 `E2EL = 3.30s` 下，集群稳态只需维持 **`L = 198` 个并发 KV 槽位**（详见 `#627`、`#649`）。
11. **公式 F11 —— Serverless PAYGO vs. 预留吞吐 PTU vs. 自建 K8s/SGLang 成本盈亏平衡率**：
    $$U_{\text{break-even}} = \frac{\text{Cost}_{\text{dedicated/mo}}}{\text{TPS}_{\max} \cdot 3600 \cdot 730 \cdot P_{\text{PAYGO/tok}}}$$
    - **架构师速查锚点**：日均水位 **`< 28%`** 选纯 Serverless PAYGO；**`28%–55%`** 选 **云端 PTU 保底 P65 + PAYGO 削峰**；**`> 55%`** 采用 **自建 On-Demand Decode + 跨可用区 MultiKueue Spot Prefill 套利**（综合单卡时薪从 `$3.20` 压至 `$1.45/h`，省 `54.7%`，详见 `#630`、`#662`）。
12. **公式 F12 —— 智算中心 `di/dt` 毫秒级功率阶跃平滑与液冷机柜（`L2A / L2L`）散热量核算**：
    $$E_{\text{supercap}} = \frac{1}{2} C \left(V_{\max}^2 - V_{\min}^2\right) \ge \Delta P_{\text{step}} \cdot \tau_{\text{ramp}}, \quad Q_{\text{DLC (kW)}} = 4.184 \cdot \dot{V}_{\text{L/s}} \cdot \Delta T_{\text{water}}$$
    - **架构师速查锚点**：`ORv3 48V 超级电容 + BESS` 将 `15ms` 同步阶跃冲击从 `75.0%` 压至 **`11.5%`**（算力损耗仅 `0.8%`）；无冷冻水老旧机房用 **L2A 液对风旁路 CDU** 免改大楼水管即可支撑 **`75 kW/柜`**，新建智算中心上 **L2L 温水直冷** 支撑 **`140 kW/柜 (PUE 1.11)`**（详见 `#668`）。

---

## 3. `#623–#670` 48 轮企业 AI 基础设施研究全景导航索引表

| 架构决策域 | 代表专题编号与核心量化结论 | 关键手算公式映射 |
| :--- | :--- | :---: |
| **1. 大模型推理并行与超长上下文 (`PD / TP / EP / USP`)** | `#623` PD 分离边界 · `#626` MTP/投机解码拐点 · `#635` DeepSeek 671B 切分 · `#669` `128K–1M` 2D USP (`15.35×` 提速) | `F02`, `F03`, `F04`, `F05` |
| **2. 智算高速网络 (`NVLink / IB / RoCEv2 / Rail`)** | `#624` RoCEv2 PFC/ECN 无损调优 · `#625` `algbw`/`busbw` 换算 · `#641` Rail-Optimized 光模块省 `38%` | `F07`, `F08`, `F09` |
| **3. 显存水位、TPM/TPS 与多模态/Agent 容量 (`Sizer`)** | `#627` 三道水位线与 Little's Law · `#661` 视频 VLM 省 `91.8%` 卡 · `#663` LazyGraphRAG 省 `99.1%` · `#667` CUA 浏览器沙箱省 `78.4%` | `F01`, `F06`, `F10` |
| **4. 云边协同、多云调度、机密计算与机房底座 (`TCO`)** | `#630` PAYGO vs. PTU 拐点 · `#662` MultiKueue Spot 省 `54.7%` · `#664` 门店边缘一体机 · `#666` 机密计算 `PPCIE` (`4.8%` 损耗) · `#668` 供电阶跃与 L2A/L2L 液冷 | `F11`, `F12` |

---

## 4. 生产立项与标书评审 30 分钟核对清单（SA Executive Checklist）

- [ ] **Step 1（第 0–5 分钟 · 算并发与 TPM）**：用 **F10** 将客户峰值 QPS 与输入/输出长度折算为集群 `TPM` 与 Little's Law 并发槽位 $L_{\text{conc}}$，挤干按“总注册人数 × 100% 在线”虚报的泡沫。
- [ ] **Step 2（第 5–12 分钟 · 三道水位线算卡）**：用 **F01/F02/F03** 分别核算显存水位（强制开启 `FP8 KV`）、HBM 带宽水位（校核 `TPOT <= 20ms`）与 Prefill 算力水位（`>=128K` 启用 `2D USP`），取三者最大值 $\max(N_{\text{VRAM}}, N_{\text{BW}}, N_{\text{FLOPs}})$。
- [ ] **Step 3（第 12–20 分钟 · 定推理与网络拓扑）**：用 **F04/F05/F06** 决定是否启用 PD 分离、MTP 与 Prefix Caching；用 **F07/F08/F09** 锁定机内 NVLink + 跨机 400G/800G Rail-Optimized RoCEv2/IB 交换机与光模块清单。
- [ ] **Step 4（第 20–30 分钟 · 定云/自建模式与机房供电液冷）**：用 **F11** 判断 PAYGO vs. PTU vs. 自建+Spot 拐点；若自建则用 **F12** 校验机柜 `48V 超级电容` 阶跃抑制与 `L2A/L2L` 液冷 CDU 容量。
