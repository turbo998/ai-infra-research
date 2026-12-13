# 公有云旗舰智算实例（`Azure ND GB200 v6 / ND H200 v5` vs. `AWS P5en / P6` vs. `阿里云灵骏 AL128`）与托管 MaaS（`Azure Foundry PTU / AWS Bedrock GSU / 百炼 MU`）成本拐点与选型指南（`#948`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-faq.en.md`)](enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#563`)**: **[打开云端 GPU VM 家族对比、单卡时租 vs 单百万 Token 成本换算与 MaaS PTU 拐点 H5 沙盘](../h5/azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-sizer.html](../reports/enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-cards.html](../reports/enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PAYGO/PTU/K8s 全口径拐点 (`#936`)](enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-faq.md) · [阿里云全栈测评](../../docs/alibaba-cloud-ai-infra/README.md) · [单机 HGX vs NVL72 (`#924`)](enterprise-hgx-vs-multinode-rdma-vs-gb200-nvl72-dlc-imex-924-faq.md)

![Cloud AI VM SKUs vs Managed MaaS PTU TCO Sizer Summary](../../assets/svg/enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

企业在公有云上规划大模型基础设施时，面临两条路线的抉择：**路线 A 是直接购买云厂商全托管 MaaS 预留吞吐（如 `Azure AI Foundry PTU`、`AWS Bedrock Provisioned Throughput GSU`、`阿里云百炼 MU`）；路线 B 是租用底层裸金属/虚拟机 GPU 实例（如 `Azure ND H200 v5 / ND GB200 v6`、`AWS P5en.48xlarge / P6-B200`、`阿里云灵骏 ebmgn8v / AL128`）在 AKS/EKS/ACK 上自建 `vLLM / SGLang`**。

更常见的一个采购误区是：**采购部门只看“每张卡每小时租金（`$/GPU-hr`）”——觉得 `H100 (80GB)` 比 `H200 (141GB)` 每小时便宜 `15%`、比 `GB200` 便宜 `35%`，于是大举租用 `H100` 实例去跑 `DeepSeek 671B`！结果因为单台 `8× H100 (640GB)` 装不下 `671B FP8 (685GB)`，被迫跨两台机器切分，单卡有效吞吐腰斩，3 年反而多烧了 `$3.62M ~ $6.30M`！**

1. **第一铁律：严禁按“每卡每小时租金（`$/GPU-hr`）”比价，必须按“SLA 达标下的单百万 Token 成本（`$/1M Compliant Tokens`）”选 SKU！**
   $$\text{Cost per 1M Tokens} = \frac{\text{Hourly Instance Cost (\$/hr)} / 3,600}{\text{Compliant Goodput TPS (tok/s)} / 10^6}$$
   - **为什么 `H200` 单卡贵 `14%`，总账单却比 `H100` 省 `-36.5%`？** 单台 `Azure ND H200 v5` / `AWS P5en.48xlarge` 拥有 **`8 × 141 GB = 1,128 GB` HBM3e 显存** 与 **`4.8 TB/s`/卡** 带宽，**1 台机器即可完整装下满血 `671B FP8`（`685 GB`）并留出 `443 GB` 跑 KV Cache**！免去跨机张量切分后，单卡达标吞吐提升 **`1.83×`**，承接 `1,000 QPS` 从 `144× H100 ($9.92M, $0.068/1M)` 降至 **`80× H200 ($6.30M, $0.043/1M，净省 $3.62M)`**！
   - **为什么 `ND GB200 v6`（机柜级 `NVL72`）是超大规模 MoE 的终极降本王牌？** 凭借 `1.8 TB/s` 铜背板将 72 卡 `All-to-All` 压至 `34 μs` + 原生 `NVFP4 (9,000 TFLOPS)`，单卡吞吐跃升 **`4.57×` 至 `8,450 tok/s/GPU`**，仅需 **`36× GB200 ($3.62M)`** 即可替代 `144× H100 ($9.92M)`，单百万词成本压至 **`$0.019 / 1M`（比 H100 净省 `-$6.30M / -63.5%`）**！
2. **托管 MaaS（`PTU / GSU / MU`）vs. 租用 GPU VM（`AKS / EKS`）的黄金分界线**：
   - 当月消耗 **`< 4.6B Tokens`（或需要开箱即用的闭源 `GPT-4o / o3 / Claude 3.7`、且无 3 名专职 K8s/RDMA SRE）**：无脑选 **`Azure Foundry PTU / Bedrock GSU / 百炼 MU` + `PAYGO` 溢出**；
   - 当月消耗 **`> 4.6B Tokens`、以开源模型（`DeepSeek 671B / Qwen3-235B / Llama-4`）为主且具备 K8s 运维能力**：租用 **`ND H200 v5 / ND GB200 v6`（3 年 Reserved Instance 预留折扣）** 自建 `SGLang / vLLM V1 + Envoy GIE`。

---

## ⚖️ 二、主流公有云旗舰 GPU 实例与托管 MaaS 横向选型对比矩阵（Cloud SKU Matrix）

| 云实例 / 服务型号 | 单节点 GPU 与显存总量 | 机内 Scale-Up 互联 | 跨机 Scale-Out 网络架构 | `1,000 QPS @ 671B` 所需规模与 3年 RI TCO | 达标单价 (`$/1M Tok`) | 架构师首选适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Azure ND H100 v5` / `AWS P5.48xlarge`** | `8× H100` (**`640 GB`** HBM3, `3.35 TB/s`) | `900 GB/s` NVSwitch | Azure: `8×400G IB NDR` · AWS: `3200G EFAv2` | `144× H100` (`18` 节点 · **`$9.92M`**) | `$0.068 / 1M` | 存量 `≤70B` 模型或专职 Prefill 节点（**装不下单机 671B!**） |
| **✅ `Azure ND H200 v5` / `AWS P5en.48xlarge`** | `8× H200` (**`1,128 GB`** HBM3e, `4.8 TB/s`) | `900 GB/s` NVSwitch | Azure: `8×400G IB NDR` · AWS: `3200G EFAv3 (SRD)` | **`80× H200` (`10` 节点 · `$6.30M`)** | **`$0.043 / 1M` (`-36.5%`)** | **当前企业单机部署 `235B/400B/671B` 最成熟主力机型** |
| **🚀 `Azure ND GB200 v6` / `AWS P6-B200`** | 机柜 `72× B200` (**`13.8 TB`** HBM3e, `8 TB/s`) | **`72卡 1.8 TB/s 铜背板 NVLink 5`** | `800G Quantum-2 IB / XDR` 或 `EFAv4` | **`36× GB200` (半机柜 IMEX 域 · `$3.62M`)** | **`$0.019 / 1M` (`-72.1%`)** | **千 QPS 级 `671B/1T MoE` 与超长思维链 `<think>` 终极底座** |
| **🇨🇳 `阿里云灵骏 AL128 / ebmgn8v`** | 超节点高密算力 + 大显存 | 高速 Scale-Up 域 | **`HPN 7.0` 双平面多轨无损以太网** | 极具竞争力的本土合规与百炼混部 TCO | `$0.025~$0.038` | **国内数据合规、百炼 `PTU/MU` 混合云与通义 Qwen3 全栈** |
| **🎫 托管 MaaS (`Foundry PTU / Bedrock GSU`)** | 按吞吐配额交付（免管卡） | 云商底层透明托管 | 云商托管 + 原生网关限流溢出 | 中小规模免除 `$0.96M` SRE 固定人力 | `$0.085~$0.180` | **闭源模型 (`GPT-4o/Claude`) 或 `<4.6B Tok/月` 零运维团队** |

---

## 💬 三、架构师灵魂拷问与步步手算（Soul-Searching Q&A & Step-by-Step Math）

### Q1：Azure 的 `InfiniBand NDR` 和 AWS 的 `EFA (Elastic Fabric Adapter SRD)` 在跑跨机大模型时有什么本质区别？

1. **`Azure ND H200 v5 / GB200 v6`（原生 `InfiniBand NDR 400G / XDR 800G`）**：
   - 采用纯硬件无损 Credit 流控、极低延迟（`~1.6 μs`）并支持交换机芯片网内规约（`IB SHARP`），对 **`DeepSeek DeepEP (IBGDA / NVSHMEM)` 单边原语支持最原生**；
2. **`AWS P5en.48xlarge / P6`（`EFAv3 / EFAv4` 基于 `SRD Scalable Reliable Datagram` 协议）**：
   - AWS 不使用依赖 PFC 无损流控的传统 RoCEv2，而是自研了 **原生多路径逐包喷洒 + 网卡硬件乱序重排协议 `SRD`**，通过 `aws-ofi-nccl` 插件对接 NCCL，天然不怕 ECMP 哈希极化与 PFC 死锁，但在使用强依赖 `IB Verbs / IBGDA` 门铃的定制内核时需确认 `libfabric` 适配版本。

---

## 🏗️ 四、企业云端算力“托管 MaaS PTU + 自建 GPU VM 集群”混合分层架构（Reference Architecture）

```mermaid
flowchart TB
    Biz["企业全局 AI 流量入口"] --> Router["统一 AI 网关 (Azure APIM / Higress + Envoy GIE)"]

    Router -->|"闭源专有模型 (GPT-4o / o3 / Claude 3.7)<br/>或低频长尾业务 (<4.6B Tok/月)"| MaaS["托管 MaaS 层 (Azure Foundry PTU / Bedrock GSU / 百炼 MU)<br/>0 基础设施 SRE 负担 · P80 PTU + P20 Serverless PAYGO 溢出"]

    Router -->|"高吞吐主力开源模型 (Qwen3-235B / Llama-4)<br/>单机 8 卡即可闭环"| VM_H200["云端主力 VM 池: Azure ND H200 v5 / AWS P5en (80× H200 · $6.30M)<br/>单机 1,128 GB HBM3e 装下满血模型 · $0.043 / 1M Tokens"]

    Router -->|"超大规模稀疏 MoE (DeepSeek 671B/1T @ 1,000+ QPS)<br/>重度 All-to-All 与长思考 <think>"| VM_GB200["下一代超节点池: Azure ND GB200 v6 / AWS P6 (36× GB200 · $3.62M)<br/>NVL72 1.8 TB/s 铜背板 (34μs EP) + NVFP4 · $0.019 / 1M (净省 $6.30M!)"]
```

---

## ✅ 五、上线前核对清单（Pre-Production Checklist）

- [ ] **禁止租用 `80GB H100` 实例去硬跑满血 `671B MoE` 在线推理**：直接选 `141GB H200`（单机装下）或 `GB200 NVL72`（铜背板 + NVFP4），单百万词成本立降 `36%~72%`；
- [ ] **采购云端 GPU VM 时采用“1 年 / 3 年预留实例（Reserved Instances / Savings Plans）覆盖 P80 基荷 + Spot/PAYGO 覆盖夜间批处理与波峰”**，比按需 On-Demand 价格立省 `45%~62%`；
- [ ] **在 AWS `P5en` 上强制挂载最新 `aws-ofi-nccl` 并开启 `FI_EFA_USE_DEVICE_RDMA=1`**；在 Azure `ND v5/v6` 上确认加载 `nvidia-peermem` 与 IB SHARP。
