# 企业级云端预留吞吐（Azure OpenAI / 百炼 PTU）vs. 按量 Serverless PAYGO vs. 自建 K8s/AKS 混合弹性溢出（Spillover Gateway）与波峰削峰容量精算指南（#848）

> **核心结论（3 分钟速读版）**：企业生产 AI 流量普遍呈现强烈的 **昼夜双峰脉冲（上午 `10:00–11:30` 与下午 `14:00–16:00` 峰值高达 `600 QPS`，但 24 小时日均仅 `133.3 QPS`，峰均比高达 `4.5×`）**。如果架构师按 **100% 最高峰（`600 QPS`）全额采购专属 GPU（`64× H200`，3 年 `$4.61M`）或全额包月买断云端 PTU（`500 PTUs`）**，会导致全天 **`62.0%` 的算力在平峰与夜间空转烧钱（24h 利用率仅 `38.0%`）**；反之，若全走零售按量 Serverless PAYGO（3 年高达 `$5.84M`），或只买 `200 PTU` 却不做溢出保护，则会在早晚高峰触发 **`38.5%` 的 `HTTP 429 Too Many Requests` 报错与客户端重试雪崩**！通过洞察 **“波峰高度占 `62.5%` 峰值算力，但波峰尖端面积仅占全月总 Token 量的 `6.8%`”** 这一数学几何规律，构建 **`P80 基荷保底（24× H200 自建 AKS 或 200 PTU，承载 93.2% 月度 Token）+ P20 针尖波峰通过 Azure APIM / Envoy 网关零丢包溢出至 Serverless PAYGO（仅占 6.8% 月度 Token = 3 年仅花 $0.25M）+ 夜间潮汐回填`** 混合 FinOps 架构：实现 **`0.0%` HTTP 429 报错**，将基荷集群 24h 利用率拉满至 **`91.4%`**，常驻卡数从 `64× H200` 压至 **`24× H200`（`-62.5%`）**，3 年总 TCO 降至 **`$1.98M`（比 100% 峰值包月省 `$2.63M / -57.0%`，比纯 PAYGO 省 `$3.86M / -66.1%`）**！

![企业级云端 PTU vs Serverless PAYGO vs 自建 AKS 混合 P80/P20 削峰溢出精算图](../../assets/svg/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer-faq-summary.svg)

---

## 一、核心结论卡片：四种容量采买模式 3 年 TCO 与可用性对标表（600 QPS 峰值）

| 评估维度 | ⛔ 100% 纯 Serverless PAYGO | ⚠️ 仅按均值采买（无溢出保护） | ⚠️ 100% 按最高峰包月预留（Peak PTU / 自建） | ✅ `P80 基荷 (24×H200/200 PTU) + P20 PAYGO 溢出`（Target） |
| :--- | :--- | :--- | :--- | :--- |
| **常驻预留 GPU / PTU 规模** | `0`（全按零售 Token 计费） | `24× H200`（或 `200 PTUs`） | **`64× H200`（或 `500 PTUs`）** | **`24× H200`（或 `200 PTUs`）+ Serverless 弹性溢出** |
| **早晚高峰 `HTTP 429` 限流报错率** | `0.0%`（但共享池尾延迟波动大） | **`38.5%`（引发重试风暴瘫痪！）** | `0.0%` | **`0.0%`（网关基于实时 KV/PTU 水位毫秒级无感分流）** |
| **常驻底座 24h 算力利用率** | N/A | `78.0%` | `38.0%`（`62%` 算力在平峰/夜间闲置） | **`91.4%`（日间 `82%+` 在线 + 夜间潮汐跑离线 Batch）** |
| **PAYGO 溢出流量占全月 Token 比** | `100.0%` | `0.0%`（直接报错丢弃） | `0.0%` | **仅占 `6.8%` 月度总 Token（3 年溢出账单仅 `$0.25M`！）** |
| **3 年全口径总成本（3-Yr TCO）** | **`$5.84M`** | `$1.73M`（业务不可用） | **`$4.61M`** | **`$1.98M`（`$1.73M` 底座 + `$0.25M` 溢出，净省 `$2.63M–$3.86M`）** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型必答）

### Q1：为什么“砍掉顶部 `62.5%` 的峰值 GPU（从 64 张砍到 24 张）”，却只需要把全月 **`6.8%`** 的 Token 溢出给按量 PAYGO？
* **峰值功率（QPS 高度）与总能量（Token 面积积分）的几何不对称性**：
  - 企业日间流量曲线的最高尖峰（`225 QPS → 600 QPS` 的针尖部分）每天只持续不到 `90` 分钟；
  - 如果为了迎合这 90 分钟的针尖去买断硬件或包年 PTU，你必须为那额外 **`40 张 H200`（`64 - 24 = 40`）支付整整 3 年 `24 × 365 = 8,760 小时/年` 的固定折旧或包月租金（高达 `$2.88M`）**；
  - 而对这条 24 小时流量曲线求积分：$\frac{\int \max(0, \text{QPS}(t) - \text{QPS}_{P80})\,dt}{\int \text{QPS}(t)\,dt} = \mathbf{6.8\%}$！用按量计费的 Serverless PAYGO 承接这 `6.8%` 的针尖面积，3 年总共只需花 **`$0.25M`**——**用 `$0.25M` 的按量溢出费省下了 `$2.88M` 的常驻重资产（净赚 `$2.63M`）**！

### Q2：在 `Azure APIM` 或 `Envoy AI Gateway` 中，如何配置“优先打满 PTU/自建池、超水位零延迟溢出 PAYGO”，而不是等收到 `HTTP 429` 后再重试？
* **主动式令牌桶水位分流（Proactive Token-Bucket Spillover）vs. 被动 429 重试**：
  - **错误做法（被动重试）**：等后端 PTU 或 vLLM 返回 `429 Too Many Requests` 再由网关发起 Fallback 重试，每次请求平白增加 `+150~400ms` 往返延迟；
  - **正确做法（主动前置水位门禁）**：在网关内存维护基荷池的实时 **加权在途 Token 计数器（或读取 K8s `GIE` 的 `kv_cache_usage_perc` 指标）**——一旦基荷池水位达到 **`85%`**，新到达的普通优先级请求**无需触碰主池，直接在 `0.5ms` 内路由至备用 Serverless PAYGO 后端**，同时将 VIP 核心实时语音/高管会话锁死在低延迟主池内！

---

## 三、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **第 463 座交互式 H5 精读实验室（含 24 小时双峰流量削峰积分 SVG 图 + P80/P20 基荷分流点滑块计算器）**：[PTU vs PAYGO vs 自建 AKS 混合削峰溢出 FinOps 沙盘（`docs/h5/cloud-ptu-paygo-spillover-aks-hybrid-finops-lab.html`）](../h5/cloud-ptu-paygo-spillover-aks-hybrid-finops-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[Cloud PTU/PAYGO/AKS Spillover Sizer（`docs/reports/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer.html`）](../reports/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer-cards.html`）](../reports/enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_cloud_ptu_paygo_spillover_aks_hybrid_burst_finops_sizer/run.py`](../../experiments/enterprise_cloud_ptu_paygo_spillover_aks_hybrid_burst_finops_sizer/run.py)
