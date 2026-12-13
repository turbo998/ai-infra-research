# 企业级大模型部署模式终极选型与全口径 TCO 拐点精算：`Serverless PAYGO` vs. `预留吞吐 PTU（P80 基荷 + PAYGO 削峰）` vs. `自建 K8s/AKS + vLLM/SGLang`（含 `24×7 SRE` 人力与昼夜潮汐利用率模型）（`#916`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq.en.md`)](enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#531`)**: **[打开 PAYGO vs. PTU vs. 自建 K8s 两大利用率拐点与 P80/P20 混合削峰 H5 沙盘](../h5/paygo-ptu-self-hosted-k8s-tco-916-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-sizer.html](../reports/enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-cards.html](../reports/enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [TPM/TPS/PTU 换算 (`#915`)](enterprise-tpm-tps-ptu-littles-law-sla-metrics-915-faq.md) · [云端 PTU 与混合溢出 (`#848`)](enterprise-cloud-ptu-paygo-spillover-aks-hybrid-burst-finops-sizer-faq.md)

![Enterprise Serverless PAYGO vs PTU vs Self-Hosted K8s TCO Crossover Summary](../../assets/svg/enterprise-paygo-ptu-self-hosted-k8s-tco-crossover-916-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟看清买 API、买 PTU 还是买卡自建）

在企业 AI 平台立项时，CTO 与财务总监必问：**“我们到底是直接调公有云按量 API（`Serverless PAYGO`），还是包月买预留吞吐（`Azure OpenAI / 阿里云百炼 PTU`），还是自己在 K8s/AKS 上买 H200 跑 `vLLM / SGLang`？”**

许多团队只拿“云端 API 单价”跟“单张 GPU 满载 24 小时理论产出的 Token 成本”做静态除法，得出“自建比云 API 便宜 70%”的错误结论，结果买卡上线后发现实际成本倒挂 `2.8 倍`！因为静态除法漏掉了 **两大生产现实**：
- **现实 ①：企业流量的昼夜双峰潮汐（峰均比 `Peak-to-Average = 4.2×`）**：上午 `10:00` 与下午 `15:00` 是业务洪峰，而凌晨 `00:00–07:00` 与周末流量暴跌 `85%`。如果按 `100%` 白班峰值买断 `64× H200`，全天平均利用率只有 **`23.8%`（`76.2%` 的算力在夜间空转白烧折旧与电费！）**；
- **现实 ②：自建 K8s 智算底座的 `24×7 AI Infra SRE` 刚性人力成本（3 年约 `$0.96M`）**：维护 GPU Operator、RDMA 驱动、DCGM 坏卡隔离、vLLM/SGLang 引擎升级至少需要 `2–3` 名全职高薪工程师。

1. **全口径 TCO 的“两大黄金拐点（`26%` 利用率 & `58%` 利用率 / `4.6B Tokens/月`）”**：
   - **拐点一（`< 26%` 日均利用率 或 `< 0.6B Tokens/月`）➔ 选 `100% Serverless PAYGO + 异步 Batch API（5 折）`**：PoC 验证、低频内部工具与长尾小语种场景，千万别买 PTU 或买卡自建；
   - **拐点二（`26%–58%` 日均利用率 或 `0.6B–4.6B Tokens/月`）➔ 选 `云端预留 PTU 承接 P80 基荷（叠加 75% Prefix Cache 抵扣）+ 网关主动溢出顶部脉冲至 PAYGO`**：免去 `$0.96M` 自建 SRE 人力，又比纯 PAYGO 省下 `40%+`；
   - **拐点三（`> 58%` 日均利用率 且 `> 4.6B Tokens/月`，或有私有微调模型 / 严苛数据驻留红线）➔ 选 `自建 K8s/AKS + vLLM V1/SGLang 基荷池 + 夜间 Kueue 潮汐回填（跑蒸馏/评测/离线批处理）+ 顶部 6.8% 针尖脉冲溢出云端 PAYGO`**！
2. **几何削峰定律（`Top 62.5% Peak Height = Only 6.8% Token Area`）**：
   - 在 `600 QPS` 双峰流量下，`225 QPS → 600 QPS` 顶部的脉冲尖峰虽然占了 **`62.5%` 的峰值高度**，但由于每次只持续几十分钟，其面积仅占全月总 Token 量的 **`6.8%`**！
   - **最优混合架构**：只采购 **`24× H200`（或 `200 PTU`）承接 `93.2%` 的稳态基荷 Token**，当网关检测到基荷池队列水位达 `85%` 时，无感将顶部 `6.8%` 的脉冲请求溢出（Spillover）至云端 `PAYGO`（3 年仅花 `$0.25M`），夜间再用离线批处理/蒸馏任务把这 `24` 张卡回填至 **`91.4%` 利用率**，将 3 年全口径总 TCO 从纯 PAYGO 的 `$6.48M` / 峰值自建 64 卡的 `$5.52M` 压降至 **`$2.28M`（净省 `$3.24M–$4.20M / -58.7%`）**！

| 部署架构方案（`600 QPS` 峰值 · 月均 `18.6B Tokens`） | 24 小时有效 GPU 利用率 | `HTTP 429` 限流报错率 | 3 年硬件/云底座 + 电费 | 3 年 `24×7 SRE` 人力 + 溢出费 | **3 年全口径总 TCO** | 架构师选型结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 A：`100% Serverless PAYGO`（纯按量 API）** | 云端共享 | `0.8%–2.5%`（共享配额争抢） | `$6.48M` | `$0.00M` | **`$6.48M`** | 仅适合 `< 0.6B Tok/月` 早期探索 |
| **方案 B：`100% 按峰值自建 64× H200 K8s`** | `23.8%`（`76.2%` 夜间闲置） | `0.0%` | `$4.56M`（`64× H200`） | `$0.96M`（3 名 SRE） | **`$5.52M`** | 峰值空转严重，浪费 `40` 张卡 |
| **方案 C：`100% 按峰值买断 520 PTU`（无溢出）** | `23.8%` | `0.0%` | `$4.68M` | `$0.15M` | **`$4.83M`** | 为顶部 `6.8%` 针尖多付 `2.6×` 月租 |
| **✅ 方案 D：`24× H200 / 200 PTU 基荷 + 6.8% PAYGO 削峰 + 夜间回填`** | **`91.4%`（日夜满载）** | **`0.0%`（85% 水位无感溢出）** | **`$1.73M`（`24× H200`）** | **`$0.30M` 分摊 SRE + `$0.25M` 溢出** | **`$2.28M`** | **净省 `$3.24M–$4.20M (-58.7%)`** |

---

## 🏗️ 二、昼夜双峰流量 P80/P20 削峰溢出与夜间潮汐回填架构图

```mermaid
flowchart TB
    Traffic["企业全天双峰流量 (峰值 600 QPS · 均值 143 QPS · 月总 18.6B Tokens)"] --> GW["企业 AI Gateway (Azure APIM / Envoy AI Gateway)<br/>实时监控基荷池 KV 水位与 TTFT 队列"]

    GW -->|"93.2% 稳态流量 (<= 225 QPS 基荷线)"| Base["常驻基荷池: 24× H200 K8s (vLLM/SGLang) 或 200 PTU<br/>开启 75% Prefix Cache · 3 年底座成本仅 $1.73M"]
    GW -->|"顶部 6.8% 脉冲尖峰 (> 85% 水位自动触发 Spillover)"| Burst["弹性削峰层: 公有云 Serverless PAYGO API<br/>免买 40 张闲置卡! 3 年溢出账单仅 $0.25M · 0.0% HTTP 429"]

    Night["夜间与周末波谷 (00:00–07:00 · 在线流量仅 15%)"] -->|"K8s Kueue 低优抢占队列自动拉起"| Backfill["夜间潮汐回填任务 (Tidal Backfill)<br/>• 671B 教师合成数据与 14B 蒸馏训练<br/>• 百万页文档离线 ETL 与回归评测<br/>将 24× H200 全天综合利用率从 23.8% 拉升至 91.4%!"]
    Backfill -.->|"早 08:30 在线流量回升: <2s 优雅让出 GPU"| Base
```

---

## ✅ 三、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **做自建 vs. 云端 TCO 对比时，必须把 `$0.96M / 3年` 的 `24×7 SRE` 人力成本与昼夜峰谷比（`~4.2×`）放进公式**；
- [ ] **严禁按 `100%` 瞬时峰值买断 GPU 或 PTU**：按 `P80` 基荷水位定容，顶部 `6%–10%` Token 面积交由 AI 网关自动溢出到 `Serverless PAYGO`；
- [ ] **自建 K8s 集群必须配置 `Kueue` 高低优先级抢占队列**，用夜间蒸馏、批量文档解析和离线评测填平凌晨算力波谷。
