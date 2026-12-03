# 企业 AI 平台端到端选型指南：`Serverless PAYGO` vs. `预留吞吐 PTU` vs. `自建 K8s/AKS + vLLM V1/SGLang` 含工程人力全口径成本拐点、五大 `AI Gateway`（`Azure APIM / Envoy GIE / LiteLLM / Kong / Higress`）对比与 `2026` 七大 `AI Infra` 能力突破雷达（`#744`）

> **Language / 语言**: **简体中文** | [English](./enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-lab.html) · [🧮 交互式容量计算器 (Sizer)](../reports/enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_cloud_paygo_ptu_aks_tco_gateway_2026_breakthrough_radar_sizer/run.py)

![Enterprise Cloud PAYGO vs PTU vs Self-Hosted AKS TCO, AI Gateway & 2026 Breakthrough Radar Summary](../../assets/svg/enterprise-cloud-paygo-ptu-aks-tco-gateway-2026-breakthrough-radar-sizer-faq-summary.svg)

---

## 📌 一、3 分钟核心结论卡片（Executive Summary for Cloud & AI Solution Architects）

在为企业规划统一大模型平台时，Cloud & AI Solution Architect 最常被 CTO/CIO 追问三个战略问题：**① 什么流量规模用按量 `PAYGO`、什么规模买 `PTU`、什么时候才值得招人自建 `K8s/AKS + vLLM/SGLang`？② 企业级 `AI Gateway` 该选 `Azure APIM`、`Envoy AI Gateway (K8s GIE)`、`LiteLLM`、`Kong` 还是 `Higress`？③ 2026 年业界最新 AI Infra 能力突破有哪些必须纳入架构蓝图？**

1. **把“资深 GPU SRE 工程人力成本（`2 FTE × $180K/年 = $30,000/月`）”纳入总账后的两大真实 TCO 拐点**：
   - **第一道拐点（日均利用率 `24%` 或月消耗 `120 亿 Tokens/月`）**：低于此线时，**`Serverless PAYGO + 75% Prompt Caching + 异步 Batch API (5折)`** 最省钱（探索期盲目买卡自建会因 `$30K/月` SRE 人力 + `76%` 算力闲置导致总成本倒挂 `2.35×`）。
   - **第二道拐点（日均利用率 `58%` 或月消耗 `550 亿 Tokens/月`）**：在 `120 亿–550 亿 Tokens/月` 区间，首选 **`P65 保底 PTU + 35% 波峰自动溢出 Cached PAYGO`**（零运维人力且锁死 SLA）；一旦跨过 **`550 亿 Tokens/月`（如本算例 `900 亿 Tokens/月`）或有严格数据不出域合规要求**，**`自建 AKS/K8s (16× H200 SGLang/vLLM V1 基荷) + 云端波峰溢出`**（含 `2 FTE` SRE 人力合计 **`$64,960/月`** = 3 年 **`$2,338,560`**）比纯按量 `PAYGO`（3 年 `$8,424,000`）净省 **`$6,085,440 / -72.2%`**，比 `100%` 峰值买满 `PTU`（3 年 `$9,633,600`）净省 **`$7,295,040 / -75.7%`**，全口径单百万 Token 成本降至 **`$0.72 / 1M`（纯算力仅 `$0.39 / 1M`）**！
2. **AI Gateway 黄金架构：“北向企业治理网关（`Azure APIM / Kong / Higress`）+ 南向 KV 感知推理网关（`Envoy AI Gateway + K8s GIE EPP`）”双层协同**：
   - 传统轮询（Round-Robin）网关无视后端 GPU 显存中的 Prefix Cache 分布，导致多实例下前缀缓存命中率从单机的 `85%` 暴跌至 **`24.5%`**；而通过南向 **`Envoy AI Gateway (K8s Gateway API Inference Extension EPP)`** 实时感知各 `vLLM/SGLang` 实例的 **KV 前缀树哈希与排队深度**，将集群全局 Prefix Cache 命中率拉升至 **`91.8%`**，`P99 TTFT` 提速 **`4.12×`（`1,180 → 286 ms`）**，网关代理开销仅 **`1.35 ms`**！

```mermaid
flowchart TB
    App["42 个企业 AI 应用 · 900亿 Tokens/月\n(峰值 360 QPS · 3.2x 早晚波峰 · 75% 共享前缀)"] --> North["北向企业 AI Gateway (Azure APIM / Kong / Higress)\nEntra ID OBO 鉴权 · 部门 Token 配额分账 · 内容安全护栏 · PTU->PAYGO 2ms 溢出"]
    North -->|"82% 私有/稳态流量"| South["南向推理调度网关 (Envoy AI Gateway + K8s GIE EPP)\n实时感知全局 Prefix-Tree KV 缓存命中 (91.8%) + 队列水位负载均衡 (<1.35ms)"]
    North -->|"18% 跨洋波峰/外部闭源调用"| Cloud["公有云托管池: Azure Foundry PTU + Cached PAYGO 溢出"]
    South --> K8s["自建 AKS/K8s GPU 底座: 16× H200 (SGLang + vLLM V1 + Mooncake PD)\n含 2 名 GPU SRE 全口径 TCO = $2.34M / 3年 (比 100% 峰值 PTU 净省 $7.30M / -75.7%)"]
```

---

## 🔍 二、架构师灵魂拷问 Q&A（全口径 TCO 公式与五大网关深度横评）

### Q1：为什么算自建 GPU 成本时不能只算显卡折旧与电费？含 SRE 人力的三阶 TCO 手算公式是什么？

很多团队算自建成本时只用 `16 张 H200 × $2.26/h = $26,035/月`，却漏掉了生产级 Kubernetes 智算集群必需的 **专职 AI Infra / MLOps 工程师人力（`2 FTE × $15,000/月 = $30,000/月`）**、RDMA 网络/存储分摊与波峰云溢出费用：
$$\text{Cost}_{\text{Self-Hosted/mo}} = N_{\text{GPU}} \cdot C_{\text{GPU+Power+Net}} + N_{\text{FTE}} \cdot C_{\text{SRE}} + \text{Tokens}_{\text{burst}} \cdot P_{\text{Cached\_PAYGO}}$$

| 月度 Token 规模与日均负载率 | 方案 A：无缓存纯按量<br>(`Uncached PAYGO`) | 方案 B：按 100% 峰值买满 `PTU`<br>(`3.2×` 峰均比 · 夜间空转) | 方案 C：云原生 `P65 PTU` +<br>`Cached PAYGO` 波峰溢出 (`0 SRE`) | 方案 D：自建 `AKS/K8s H200` +<br>云溢出 (**含 `$30K/月` `2 FTE` 人力**) | 架构师选型决断 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`60 亿 Tok/月` (`Duty = 14%`)** | `$15,600 / 月` | `$35,680 / 月` ❌ | **`$11,400 / 月`** ✅ | `$43,800 / 月` ❌ *(人力占比 68%)* | **选 `Cached PAYGO / 小额 PTU`**（切勿招人自建） |
| **`240 亿 Tok/月` (`Duty = 38%`)** | `$62,400 / 月` | `$71,360 / 月` ❌ | **`$29,800 / 月`** ✅ | `$48,200 / 月` | **选 `P65 保底 PTU + PAYGO 溢出`**（云原生最优区） |
| **`550 亿 Tok/月` (`Duty = 58%` 拐点)** | `$143,000 / 月` | `$148,600 / 月` ❌ | `$56,400 / 月` | **`$55,800 / 月`** ✅ | **自建 K8s 正式反超纯云端 PTU** |
| **`900 亿 Tok/月` (`Duty = 74%` 主力)** | `$234,000 / 月` | `$267,600 / 月` ❌ | `$94,200 / 月` | **`$64,960 / 月` (`-75.7%`)** ✅ | **选 `16× H200 自建基荷 + 云溢出`（3 年净省 `$729.5万`）** |

---

### Q2：`Azure APIM`、`Envoy AI Gateway (K8s GIE)`、`LiteLLM`、`Kong AI Gateway` 与 `Higress` 五大网关各自擅长什么？

| AI Gateway 选型 | 核心技术栈与性能开销 (`@ 500 QPS`) | 企业北向治理（鉴权 / 计费 / 护栏 / 多云 failover） | 南向 GPU 推理感知（`KV Prefix-Tree` / 队列深度路由） | 最佳适用定位与推荐组合 |
| :--- | :--- | :--- | :--- | :--- |
| **1. `Azure API Management (APIM)`** | 云原生托管 PaaS (`~2.2 ms`) | **极强**：原生 `Entra ID OBO`、Normalized Token 限流、`Content Safety`、`PTU → PAYGO` 自动降级 | 无原生自建 GPU 显存块感知（需配合南向 GIE） | **微软云企业北向总网关首选** |
| **2. `Envoy AI Gateway` (`K8s GIE EPP`)** | C++ + Go Endpoint Picker (**`1.35 ms` · 内存省 `92%`**) | 基础 OIDC / Rate Limit | **行业标杆**：原生读取 `vLLM/SGLang` 实时 KV 水位与前缀哈希，缓存命中率 **`91.8%`** | **自建 K8s/AKS 集群南向推理调度网关首选** |
| **3. `Alibaba Higress AI Gateway`** | Envoy + Wasm 插件 (`1.45 ms` · 热更新零断连) | 强：内置 20+ 国内/海外大模型协议转换、实体校验语义缓存、Token 级限流 | 支持基于一致性哈希与前缀亲和路由 | **混合云 / 阿里云与开源云原生一体化网关首选** |
| **4. `Kong AI Gateway`** | Nginx / Rust 高性能内核 (`1.60 ms`) | 极强：企业存量微服务 API 与 AI Prompt 审计/PII 脱敏统一纳管 | 插件级路由，缺乏深层 GPU Paged-KV 感知 | **已大规模使用 Kong Enterprise 的跨国企业北向层** |
| **5. `LiteLLM Proxy`** | Python FastAPI (`8.5–14.0 ms` · 高并发需多副本) | 强：支持 `100+` 模型统一 OpenAI 格式转换、按团队预算/Key 快速分账 | 实验性前缀路由 | **研发团队内部快速原型 / 中小流量（`<100 QPS`）聚合器** |

---

## 🚀 三、每日追踪必读：`2026` 业界七大 `AI Infra` 核心能力突破雷达（SA 架构行动清单）

| 序号 | 2026 核心能力突破领域 | 代表项目 / 硬件 / 协议标准 | 核心量化收益（对比 2024–2025 传统方案） | 解决方案架构师（SA）落地行动项 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **分布式推理编排与亚秒级角色热翻转** | `NVIDIA Dynamo` + `NIXL` + `Mooncake` | P/D 池配比失衡在 **`1.8 秒`** 内通过 Pinned-DRAM 零重启完成 `Flex` 角色翻转；逐层 KV 传输隐藏 **`88%`** 延迟 | 新建 `≥16` 卡集群标配 `12.5%–20% Flex` 弹性双模节点 |
| **2** | **零开销调度器与分段图编译** | `vLLM V1` (`Piecewise CUDA Graph`) & `SGLang Radix` | 消除 Python 调度器主线程阻塞，混合 `Chunked Prefill` 全程享 CUDA Graph 加速，吞吐提升 **`1.54×–2.1×`** | 将存量 `vLLM v0.6` 全面升级至 `vLLM V1` 或 `SGLang` |
| **3** | **潜向量与混合线性注意力压缩 KV** | `DeepSeek MLA` (`34.3 KiB/tok`) & `3:1 Hybrid Mamba-2` | 单序列 `64K` KV 显存与跨机 PD RDMA 流量同步锐减 **`-78.5%`**，`256K` Prefill 提速 **`6.8×`** | `≥32K` 长上下文场景优先选 `MLA` 或 `3:1 Hybrid` 模型底座 |
| **4** | **硬件原生 `NVFP4` 与 72 卡铜背板超节点** | `Blackwell B200/B300 (288GB)` & `GB200 NVL72 (MNNVL)` | 单卡算力/显存翻倍，`130 TB/s` 机柜级铜背板支撑 `EP=72`，单百万 Token 成本压至 **`$0.014–$0.042`** | 单柜 **`>45 kW` 强制规划冷板液冷 (`DLC`)**，Decode 池优先引入 `FP4` |
| **5** | **原生多词预测与特征级投机解码** | `DeepSeek Native MTP` & `EAGLE-3` | 无需独立草稿模型，单步前向产出 **`1.82–2.45` 个无损 Token**，交互式 `TPOT` 压至 **`6.8–14.4 ms`** | 在 $B_{\text{local}} \le 48$ 的代码/语音/Agent 交互池默认开启 `MTP/EAGLE-3` |
| **6** | **K8s 原生 KV 感知推理网关标准** | `K8s Gateway API Inference Extension (GIE EPP)` | 替代盲目轮询，根据 GPU 实时 `KV Cache` 命中率与队列水位路由，全局前缀命中率从 `24.5%` 跃升至 **`91.8%`** | 在 K8s 集群用 `Envoy AI Gateway + GIE EPP` 替换普通 Nginx Ingress |
| **7** | **超以太网无损喷洒与 GPU 直发 RDMA** | `UEC 1.0 / Spectrum-X` + `DeepEP IBGDA` | 逐包自适应喷洒 + 硬件乱序重组消除 ECMP 碰撞，MoE 跨机 `All-to-All` 延迟降至 **`8.2 µs`（`95.2%` 线速）** | 百卡至千卡训推一体集群采用 `1:1 Rail` AI 以太网，省 `-44.2%` 网络 CapEx |

---

## 📊 四、`900 亿 Tokens/月` 企业平台四大架构方案 3 年 TCO 决算表

| 评估维度 | 方案 1：无缓存纯按量 `PAYGO`<br>+ 传统轮询网关 (`Round-Robin`) | 方案 2：`100%` 峰值买满云端 `PTU`<br>(`1,030 PTUs` · 夜间空转) | 方案 3：云原生 `P65 PTU`<br>+ `APIM` 波峰溢出 `Cached PAYGO` | 方案 4（`#744` 推荐）：`AKS 16×H200` 自建基荷<br>**+ `APIM×Envoy GIE` 双层网关 + 云端溢出** |
| :--- | :---: | :---: | :---: | :---: |
| **集群/云配额与工程人力** | `0 PTU` (`0 SRE`) | `1,030 PTUs` (`0 SRE`) | `360 PTUs + 溢出` (`0 SRE`) | **`16× H200` + `2 FTE SRE ($30K/月)` + 云溢出** |
| **全局 `Prefix Cache` 命中率** | `0.0%` | `24.5%` *(轮询打散)* | `75.0%` | **`91.8%` (`Envoy GIE EPP` 前缀树亲和路由)** |
| **`P99 TTFT` 首字延迟** | `1,420.0 ms` ❌ | `680.0 ms` ⚠️ | `390.0 ms` ✅ | **`286.0 ms` ✅（比无缓存快 `4.97×`）** |
| **月度全口径总账单 (`Monthly`)** | `$234,000 / 月` | `$267,600 / 月` ❌ | `$94,200 / 月` | **`$64,960 / 月`（含 `$30K` SRE 人力与云溢出）** |
| **3 年全口径总拥有成本 (`3-Yr TCO`)** | `$8,424,000` | `$9,633,600` | `$3,391,200` | **`$2,338,560`（比峰值 PTU 净省 `$7,295,040 / -75.7%`）** |
| **全口径单百万 Token 成本** | `$2.60 / 1M` | `$2.97 / 1M` | `$1.05 / 1M` | **`$0.72 / 1M`（纯算力边际成本仅 `$0.39 / 1M`）** |

---

## ✅ 五、生产落地核对清单（Pre-Production Checklist）

- [ ] **未达 `550 亿 Tokens/月`（或无强监管物理隔离要求）前，优先采用 `P65 PTU + Cached PAYGO 溢出`**：避免过早背负每年 `$360K` 的专职 GPU SRE 团队固定成本。
- [ ] **部署“北向 `APIM / Kong / Higress` + 南向 `Envoy GIE EPP`”双层网关**：北向管权限、配额、审计与跨云容灾，南向管 GPU `KV Cache` 前缀树亲和路由。
- [ ] **将 2026 七大 AI Infra 突破纳入季度架构演进路线图**：优先落地 `vLLM V1 / SGLang`、`DeepSeek MLA / 3:1 Hybrid`、`MTP` 投机解码与 `K8s GIE` 路由。
