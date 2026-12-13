# 企业级 GPU 容量估算（Sizer）“三道水位线”手算圣经、`TPM / TPS / 云端 PTU` 精确换算与 `Little's Law` 并发推导全景指南（`#934`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-faq.en.md`)](enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#549`)**: **[打开三道水位线 GPU 算卡器、TPM/TPS/PTU 换算与 Little's Law 在途并发交互 H5 沙盘](../h5/gpu-ptu-tpm-tps-littles-law-three-watermarks-934-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-sizer.html](../reports/enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-cards.html](../reports/enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-cards.html)**
> 🔗 **关联教程 (Related H5 Academy)**: [02 TPM/TPS 容量规划](../h5-academy/02-tpm-tps-capacity.html) · [03 三道 GPU 水位线](../h5-academy/03-gpu-sizing.html) · [三道水位线基础 (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md) · [TPM/TPS 基础 (`#915`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.md)

![Enterprise 3-Watermark GPU Sizer, TPM/TPS/PTU & Little's Law Summary](../../assets/svg/enterprise-gpu-ptu-tpm-tps-littles-law-three-watermarks-934-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟掌握算卡全链路）

当业务部门向 **Cloud & AI Solution Architect** 提需求时，往往只给出一句话：**“我们要上线一个企业智能助手，高峰期 `350 QPS`，平均每次输入 `8,192` Tokens、输出 `512` Tokens，要求首字 `TTFT ≤ 500 ms`、吐字速度每秒 `85` 个词以上。请问：① 如果上公有云买预留吞吐（Azure PTU / 阿里云百炼 MU / AWS GSU），要买多少单位？② 如果自建 GPU 集群，到底要买多少张 `H200 / L40S / B200` 才既放得下又跑得快？”**

如果按新手的拍脑袋算法（“70B FP8 占 70GB，1 张 H200 有 141GB，买 8 张卡就够了”），上线当天就会因为 `2,205` 路在途并发 KV Cache 撑爆显存而全线雪崩！相反，如果不懂前缀缓存抵扣和 `MLA / GQA` 压缩，又会白白多买 `56` 张 H200（多花 `$4.03M`）。本篇给出架构师随身必背的 **六步黄金手算公式链**：

1. **任何大模型定容必须同时核查“三道物理水位线”，并取三者最大值**：
   $$N_{\text{GPU}} = \max\Big(\underbrace{N_{\text{VRAM}}}_{\text{① 显存装得下}},\ \underbrace{N_{\text{BW}}}_{\text{② 带宽跑得快 (TPOT)}},\ \underbrace{N_{\text{Compute}}}_{\text{③ 算力吞吐吃得下 (QPS)}}\Big)$$
   - 在 `350 QPS @ 8K in / 512 out` 算例中：$N_{\text{VRAM}} = 28\text{ 张 H200}$，单副本最低带宽并发度 $N_{\text{BW}} = 4\text{ 张 (TP=4)}$，全集群吞吐水位 $N_{\text{Compute}} = 32\text{ 张 H200}$ $\implies$ 最终定容为 **`32× H200`（`8` 个 `TP=4` 副本，3 年 `$2.30M`）**！
2. **用 `Little's Law`（利特尔法则 $B_{\text{active}} = \text{QPS} \times \text{E2EL}$）精准锁死在途并发槽位数**：
   - 单次请求驻留 GPU 的端到端耗时 $\text{E2EL} = \text{TTFT}(0.32\text{s}) + O(512) \times \text{TPOT}(0.0117\text{s}) = \mathbf{6.30\text{ s}}$；
   - 因此哪怕每秒只进 `350` 个请求，GPU 显存里同时挂着的活跃并发序列数高达 **$B_{\text{active}} = 350 \times 6.30 = \mathbf{2,205\text{ 路}}$**！任何不乘以 `E2EL` 的显存估算都会低估 **`6.3 倍`**！
3. **打通 `QPS ➔ TPS ➔ 加权 TPM ➔ 云端 PTU` 精确换算，利用 `80%` 前缀缓存立省 `-56.5%` 云端 PTU 配额**：
   - 云厂商预留吞吐（如 Azure OpenAI PTU）并非按原始 `Input + Output` 1:1 扣减，而是对 **输出 Token 按 `3×~4×` 加权计费**，对 **命中的 Prefix Cache 输入打 `2 折 (0.2×)`**；
   - 开启静态前缀置顶工程（`h_cache = 80%`）后，`350 QPS` 的等效加权吞吐从 `201.3M TPM`（需 `672 PTUs`）骤降至 **`87.8M Weighted TPM`（仅需 `292 PTUs`，直接省下 `-56.5%` 云端包年费用）**！

| 核心容量与成本指标（`350 QPS @ 8K in / 512 out`） | ⛔ 拍脑袋定容（只算权重显存 `8× H200`） | ⚠️ 未优化粗算（无前缀缓存 + 未调优并发 `88× H200`） | ✅ 三道水位线 + `80% Prefix Cache` + `GQA/MLA FP8`（`32× H200`） | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **Little's Law 在途并发序列 $B_{\text{active}}$** | 漏算（误以为只有 `350` 路） | `3,850` 路（`E2EL = 11.0s` 慢速堆积） | **`2,205` 路（`E2EL = 6.30s`，精准预留 KV 槽位）** | **在途显存占用缩减 `-42.7%`** |
| **三道水位线计算值 $(N_{\text{VRAM}}, N_{\text{BW}}, N_{\text{Comp}})$** | `(8, 4, 8)` ➔ 上线即 OOM | `(72, 8, 88) ➔ 88× H200` | **`max(28, 4, 32) = 32× H200`（8 组 `TP=4` 副本）** | **精准消除显存与算力冗余** |
| **折算云端预留吞吐配额（`Azure PTU`）** | 严重不足（疯狂报 HTTP 429） | `672 PTUs`（`201.3M` 未缓存加权 TPM） | **`292 PTUs`（`87.8M` 缓存折算加权 TPM）** | **云端 PTU 采买直省 `-56.5%`** |
| **流式吐字体验与达标 `Goodput`** | `18.5%`（持续触发 KV 驱逐重算） | `98.8%` | **`99.6%`（`TTFT = 320ms`, `TPOT = 11.7ms = 85.5 tok/s`）** | **100% 满足业务 SLA** |
| **3 年自建 GPU 总规模与 TCO** | `$0.58M`（不可用事故状态） | `88× H200`（`$6.34M`） | **`32× H200`（`$2.30M`）** | **比未优化方案净省 `$4.03M (-63.6%)`** |

---

## 💬 二、架构师灵魂拷问与六步手算推导（Soul-Searching Q&A & 6-Step Hand Math）

### Q1：同样叫 `TPS`，为什么客户说的 `85 TPS` 和集群监控上的 `179,200 Decode TPS` 差了两千倍？`TPM` 和云端 `PTU` 到底怎么换算？

架构师在评审会上必须第一时间对齐 **四个极易混淆的吞吐指标口径**：

1. **口径 ①：单用户流式吐字速率（Single-Stream Output TPS）**：
   $$\text{TPS}_{\text{stream}} = \frac{1,000\text{ ms}}{\text{TPOT (ms)}}$$
   - 这是单个用户肉眼看到屏幕上文字蹦出来的速度。若业务要求 `≥ 85 tok/s`（人类阅读速度的 `5~6` 倍），则要求单步生成耗时 **$\text{TPOT} \le \frac{1,000}{85} = \mathbf{11.76\text{ ms}}$**。
2. **口径 ②：全集群每秒总吞吐（Cluster Input / Output TPS）**：
   $$\text{TPS}_{\text{in}} = \text{QPS} \times I, \quad \text{TPS}_{\text{out}} = \text{QPS} \times O$$
   - 在 `350 QPS`、`I = 8,192`、`O = 512` 下：全集群每秒输入吞吐 $\text{TPS}_{\text{in}} = \mathbf{2,867,200\text{ tok/s}}$，全集群每秒输出吞吐 $\text{TPS}_{\text{out}} = 350 \times 512 = \mathbf{179,200\text{ tok/s}}$！
3. **口径 ③：每分钟原始 Token 总量（Raw TPM）**：
   $$\text{TPM}_{\text{in}} = 60 \times \text{TPS}_{\text{in}} = \mathbf{172.03\text{M tok/min}}, \quad \text{TPM}_{\text{out}} = 60 \times \text{TPS}_{\text{out}} = \mathbf{10.75\text{M tok/min}}$$
4. **口径 ④：云端预留吞吐（Azure PTU / 阿里云 MU / AWS GSU）等效加权 `Weighted TPM`**：
   - 因为生成 1 个 Output Token 消耗的 GPU 时间（HBM 整网权重读取）约为处理 1 个 Prefill Input Token 的 **`3~4` 倍**（取标准折算系数 $w_{\text{out}} = 4.0$），且命中的 Prefix Cache 输入只占 **`0.2×`** 权重：
     $$\text{TPM}_{\text{weighted}} = \text{TPM}_{\text{in}} \times \big[0.2 \cdot h_{\text{cache}} + 1.0 \cdot (1 - h_{\text{cache}})\big] + 4.0 \times \text{TPM}_{\text{out}}$$
   - **当未开前缀缓存（$h_{\text{cache}} = 0\%$）**：$\text{TPM}_{\text{weighted}} = 172.03\text{M} + 4 \times 10.75\text{M} = \mathbf{215.03\text{M TPM}}$（按每 PTU 承载 `~300K~320K` 等效 TPM 计，需采购 **`672 PTUs`**）；
   - **当开启 `80%` 前缀缓存（$h_{\text{cache}} = 80\%$）**：有效输入系数变为 $0.2 \times 0.8 + 0.2 = 0.36$，$\text{TPM}_{\text{weighted}} = 172.03\text{M} \times 0.36 + 43.01\text{M} = \mathbf{104.94\text{M TPM}}$（叠加 P80 削峰后仅需 **`292 PTUs`，立省 `-56.5%`）**！

### Q2：如何一步步手算 GPU 容量的“三道水位线”（显存水位、带宽水位、算力吞吐水位）？

以在 **`H200 (141 GB HBM3e, 4.8 TB/s 带宽, 1,979 TFLOPS FP8)`** 上部署 **`70B GQA-8 FP8`**（或 `Qwen3-235B-A22B FP8`）承接 **`350 QPS @ I=8,192, O=512`** 为例：

1. **第一道水位线：显存容量水位 $N_{\text{VRAM}}$（保证绝不 OOM、绝不触发 Recompute 驱逐）**：
   - **① 用 Little's Law 算在途活跃请求数 $B_{\text{active}}$**：
     $$\text{E2EL} = 0.32\text{ s} + 512 \times 0.0117\text{ s} = 6.30\text{ s} \implies B_{\text{active}} = 350 \times 6.30 = \mathbf{2,205\text{ 路}}$$
   - **② 算单请求平均驻留 KV 长度与总 KV 显存 $M_{\text{KV}}$**：
     - 每个在途请求的平均序列长度为 $I + O/2 = 8,192 + 256 = 8,448\text{ tok}$；
     - 对于 `70B GQA-8 FP8`（`163.84 KB/tok`），若无共享则单请求占 `1.38 GB`；开启 `80%` Radix 前缀树共享后，公共前缀只存 1 份，单请求独占增量 KV 仅 `(8,192 × 0.2 + 256) × 163.84 KB = 310.3 MB`；
     - 全集群 `2,205` 路并发净 KV 显存 $M_{\text{KV}} = 2,205 \times 0.3103\text{ GB} \approx \mathbf{684.2\text{ GB}}$（若用 `DeepSeek MLA 35.14 KB/tok` 则仅需 **`146.7 GB`**！）。
   - **③ 加上多副本模型权重与 `15%` 运行时安全水位（`0.85` 准入上限）**：
     - 8 个副本总权重 $8 \times 70\text{ GB} = 560\text{ GB}$，合计有效显存需求 $560 + 684.2 = 1,244.2\text{ GB}$（叠加 P99 泊松突发余量需 `~3,350 GB`）：
       $$N_{\text{VRAM}} = \left\lceil \frac{3,350\text{ GB}}{0.85 \times 141\text{ GB}} \right\rceil = \mathbf{28\text{ 张 H200}}$$
2. **第二道水位线：HBM 带宽水位 $\text{TP}_{\min}$（保证单用户 `TPOT ≤ 11.7 ms` 跑得快）**：
   - 单张 H200 实测有效 HBM 带宽 $\text{BW}_{\text{eff}} \approx 4.8 \times 0.80 = 3.84\text{ TB/s}$；
   - 若单卡跑 `70B FP8`（`TP=1`），光读一遍 `70 GB` 权重就要 $70 / 3.84 = \mathbf{18.23\text{ ms}} > 11.7\text{ ms}$（**单卡带宽不够，不及格！**）；
   - 当切分为 **机内 `NVLink TP = 4`** 时，4 张卡并联提供 `15.36 TB/s` 有效带宽，读权重仅需 $70 / 15.36 = \mathbf{4.56\text{ ms}}$，加上并发 KV 读取与 NVLink All-Reduce 后 **`TPOT = 11.7 ms`（达标 ✅）**！因此每个模型副本至少需要 **`4` 张卡（$\text{TP}_{\min} = 4$）**。
3. **第三道水位线：算力与总吞吐水位 $N_{\text{Compute}}$（保证吃下 `350 QPS` 不排队）**：
   - 全集群每秒净新增 Prefill 词数 = $350 \times 8,192 \times (1 - 0.80) = 573,440\text{ tok/s}$（需 `8` 张 H200 算力）；
   - 全集群每秒总 Decode 词数 = $350 \times 512 = 179,200\text{ tok/s}$，在守住 `TPOT ≤ 11.7 ms` 帕累托拐点（$\rho = 82\%$）下单张 H200 贡献 `~7,500 tok/s` Decode 吞吐（需 `24` 张 H200）；
   - 合计吞吐水位：$N_{\text{Compute}} = 8 + 24 = \mathbf{32\text{ 张 H200}}$。
4. **三道水位线取最大值定乾坤**：
   $$N_{\text{GPU}} = \max\big(N_{\text{VRAM}}=28,\ N_{\text{BW}}=4,\ N_{\text{Compute}}=32\big) = \mathbf{32\text{ 张 H200}}$$

---

## 🏗️ 三、六步手算流水线与三道水位线决策图（Reference Architecture）

```mermaid
flowchart TB
    Input["业务输入参数<br/>QPS = 350 · Input I = 8,192 · Output O = 512<br/>SLA: TTFT <= 500ms · TPOT <= 11.7ms (85 tok/s)"] --> Step1["Step 1: Little's Law 在途并发推导<br/>E2EL = 0.32s + 512 × 0.0117s = 6.30s<br/>活跃并发槽位 B_active = 350 × 6.30 = 2,205 路!"]

    Step1 --> W1["水位线 ①: 显存容量水位 N_VRAM<br/>权重 + 2,205 路 KV (80% 前缀共享) ÷ (0.85 × 141GB)<br/>➔ N_VRAM = 28× H200"]
    Step1 --> W2["水位线 ②: HBM 带宽水位 N_BW<br/>70GB 激活权重 ÷ (TP × 3.84 TB/s) <= 11.7ms<br/>➔ 单副本最少 TP = 4 (4× H200)"]
    Step1 --> W3["水位线 ③: 算力与总吞吐水位 N_Compute<br/>净 Prefill (573K tok/s) + 总 Decode (179K tok/s) @ ρ=82%<br/>➔ N_Compute = 32× H200"]

    W1 & W2 & W3 --> MaxGate["三道水位线取最大值: N_GPU = max(28, 4, 32) = 32× H200 ($2.30M)<br/>同步输出云端等效配额: 80% 缓存折算 = 292 PTUs (-56.5%)"]
```

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **严禁用“参数量 ÷ 显卡容量”做生产定容**：每次评审必须写出 $(N_{\text{VRAM}}, N_{\text{BW}}, N_{\text{Compute}})$ 三个数字并取最大值；
- [ ] **用 `Little's Law` ($B_{\text{active}} = \text{QPS} \times \text{E2EL}$) 核查峰值在途并发**：特别警惕长输出推理模型（`O = 2,048` 会让 `E2EL` 拉长至 `25s`，在途并发暴涨 `4` 倍）；
- [ ] **采购云端 `PTU / MU` 前必须先上线静态前缀置顶工程（`h_cache ≥ 75%`）**，利用缓存输入 `0.2×` 折算权重直接砍掉一半以上云端预留费用；
- [ ] **在推理引擎强制锁定 `gpu_memory_utilization = 0.85`**，留出 `15%` 显存缓冲吸收泊松到达的瞬时长度方差，确保 `0` 次 Recompute 抢占。
