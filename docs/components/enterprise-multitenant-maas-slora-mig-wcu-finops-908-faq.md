# 企业级多部门 MaaS 模型即服务共池与百租户微调推理平台（`Multi-Tenant MaaS & Multi-LoRA Serving`）架构与选型指南：`独立 GPU 烟囱` vs. `vLLM V1 + S-LoRA 共享底座 + 硬件 MIG + 加权 Token (WCU) 分账` 精算（`#908`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-multitenant-maas-slora-mig-wcu-finops-908-faq.en.md`)](enterprise-multitenant-maas-slora-mig-wcu-finops-908-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#523`)**: **[打开 45 部门 Multi-LoRA 共池、2.4ms 热切换、MIG 隔离与 WCU 内部结算 H5 沙盘](../h5/multitenant-maas-slora-mig-wcu-908-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-multitenant-maas-slora-mig-wcu-finops-908-sizer.html](../reports/enterprise-multitenant-maas-slora-mig-wcu-finops-908-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-multitenant-maas-slora-mig-wcu-finops-908-cards.html](../reports/enterprise-multitenant-maas-slora-mig-wcu-finops-908-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [云/自建 TCO 与五大网关 (`#894`)](enterprise-ai-platform-paygo-ptu-k8s-gateway-breakthrough-radar-894-faq.md) · [三道水位线 GPU Sizer (`#893`)](enterprise-gpu-sizer-three-watermarks-tpm-tps-ptu-littles-law-893-faq.md)

![Enterprise Multi-Tenant MaaS, S-LoRA, MIG & WCU FinOps Summary](../../assets/svg/enterprise-multitenant-maas-slora-mig-wcu-finops-908-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary）

当集团 AI 中台需要同时赋能 **`45` 个业务部门（财务、法务、HR、营销、研发、供应链等）与 `120` 个部门专属微调模型（LoRA Adapters，总峰值 `400 QPS`）** 时，如果按传统“每个部门/每个微调模型独立分一套 GPU Pod（或把 LoRA 合并回主权重独立部署）”，会造成 **高达 `144× H200`（`$10.37M`）的烟囱林立，且全天平均 GPU 利用率仅有可怜的 `21.5%`**！同时，一旦某个部门跑批量长文本任务，就会把同集群其他部门的实时客服请求挤爆（Noisy Neighbor 吵闹邻居问题）。

1. **模型共池破局：用“`32× H200` 运行 `vLLM V1 + S-LoRA / Punica (BGMV)` 统一分页共享基座”替代“合并权重独立部署”**：
   - 120 个部门微调模型共享同一个只读的 `70B FP8` 主干权重（仅占 `72 GB`），每个部门的 Rank-32 LoRA 适配器仅占 **`268 MB`**！
   - 将全量 120 个 LoRA（共 `32.2 GB`）常驻在主机 `Pinned DDR5` 内存中，利用 **`S-LoRA` 统一分页池（Unified Paging Pool，将 KV Cache 与动态 LoRA 权重统一按 Page 管理）+ `BGMV` 算子（允许同一个 Batch 内不同请求同时乘各自不同的 LoRA 矩阵）**，实现 **`2.4 ms` PCIe Gen5 零停顿热切换**，叠加跨部门 `2.45×` 错峰复用系数，直接砍掉 `75%` 重复加载基座的显存浪费！
2. **虚拟化与安全隔离铁律：高密级租户用 `4× H200` 硬件 `MIG`（`0.0%` 故障/侧信道传染），严禁在多租户生产环境裸开 `CUDA MPS`**：
   - `CUDA MPS` 共享同一个 GPU 内存地址空间与硬件上下文，任意 1 个租户触发非法内存访问或 `Xid` 异常会导致同卡所有租户集体崩溃！对薪酬、并购法务等高密级小模型，必须切分 **`4× H200` 硬件 `MIG`（如 `1g.18gb / 2g.35gb` 物理隔离计算单元、显存控制器与缓存）**。
3. **防吵闹邻居与内部 FinOps 结算铁律：用“加权计算单元 `WCU (0.2× Cached : 1.0× Uncached : 4.0× Out)` + 虚拟令牌计数器公平队列（`dVTC`）”替代先来先服务（FIFO）**：
   - 按各部门真实消耗的硬件成本权重计量 `WCU`，当某部门瞬时突发超配额时自动进入 `dVTC` 低优队列，保护 P0 在线业务 **`P99 TTFT = 230 ms`（`99.7%` Goodput）**；总规模从 `144× H200`（`$10.37M`）收敛至 **`36× H200`（`32 S-LoRA + 4 MIG`，`$2.59M`，3 年净省 `$7.78M / -75.0%`）**！

| 核心评估指标（`45` 个业务部门 · `120` 个微调 LoRA · 聚合峰值 `400 QPS`） | ⛔ 反模式：45 部门独立 GPU 烟囱 / 合并权重独立部署（`144× H200`） | ⚠️ 共池但使用 FIFO 队列 + `CUDA MPS`（吵闹邻居与级联崩溃） | ✅ 推荐架构：`32×H200 S-LoRA 共享基座 (2.4ms 热切) + 4×H200 硬件 MIG + WCU dVTC 公平队列` | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **120 个微调模型权重总显存占用** | `8,640 GB`（合并主权重重复加载 `120` 份） | `1,180 GB` | **`608 GB`（`8` 份共享 `70B FP8` 基座 + `32.2 GB` 动态分页 LoRA 池，省 `-93.0%`）** | **彻底根除微调权重冗余** |
| **跨租户 LoRA 切换耗时** | `18.0 s`（冷卸载重载整份权重） | `45.0 ms` | **`2.4 ms`（PCIe Gen5 从 Host Pinned DDR5 异步预取 + 同 Batch 混跑 `BGMV`）** | **热切换提速 `7,500×`** |
| **吵闹邻居冲击下 P0 业务 `P99 TTFT`** | `240 ms`（但空闲 `78.5%`） | `4,650 ms`（被批任务饿死） | **`230 ms`（`WCU + dVTC` 虚拟令牌公平调度 + `MIG` 物理隔离，`99.7%` Goodput）** | **共享池体验胜过独占烟囱** |
| **24 小时集群综合利用率** | `21.5%` | `64.0%` | **`89.2%`（日間 45 部门 `2.45×` 错峰复用 + 夜间潮汐微调/评测回填）** | **算力利用率提升 `4.15×`** |
| **所需 GPU 规模与 3 年总 TCO** | `144× H200`（**`$10.37M`**） | `64× H200`（`$4.61M`） | **`36× H200`（`$2.59M`，平均每部门年成本仅 `$19,200/年`）** | **立省 `108` 张 H200（`-$7.78M / -75.0%`）** |

---

## 🏗️ 二、端到端多租户 MaaS 共池与 FinOps 分账架构（Reference Architecture）

```mermaid
flowchart TB
    Tenants["集团 45 个业务部门请求 (400 QPS · 携带 tenant_id & lora_id)"] --> GW["企业 MaaS 网关 (Entra ID 部门鉴权 + WCU 加权计量器)<br/>WCU = 0.2×Cached_In + 1.0×Uncached_In + 4.0×Out"]

    GW -->|"高密级/强隔离租户 (HR薪酬/并购法务)"| MIG["硬件物理隔离专区 (4× H200 · 切分 16–28 个硬件 MIG 实例)<br/>独立 SM / HBM 控制器 / L2 Cache · 0.0% 跨租户故障传染!"]

    GW -->|"40+ 常规部门 & 120 个垂域微调适配器"| DVTC["dVTC 虚拟令牌公平调度器 (Deficit Virtual Token Counter)<br/>• 保底配额内请求进入 P0 实时快队列 (P99 TTFT = 230ms)<br/>• 超额突发/批处理自动降级 P2 机会队列，零饿死其他部门!"]

    DVTC --> SLORA["S-LoRA 多适配器共享推理池 (32× H200 · vLLM V1 Unified Paging + BGMV)<br/>• HBM 常驻 70B FP8 基座 + Top-32 热 LoRA<br/>• Host Pinned DDR5 存放全量 120 个 LoRA (268MB/个)，2.4ms 零停顿换入!"]

    GW -.->|"OpenTelemetry GenAI Token 账单流"| FINOPS["ClickHouse 内部 FinOps 分账大盘 (Showback / Chargeback)<br/>对未做静态前缀置顶 (缓存率 <50%) 的部门自动展示 5× WCU 惩罚账单，倒逼架构治理!"]
```

---

## ✅ 三、生产落地核对清单（Pre-Production Checklist）

- [ ] **禁止将微调 LoRA 权重静态 Merge 回 `70B` 主模型后单独起 Pod**：统一采用 `vLLM V1 (--enable-lora --max-loras 16 --max-cpu-loras 128)` 实现单基座百适配器共池；
- [ ] **多租户 GPU 切卡坚持“生产隔离用硬件 `MIG`、开发调试用 `HAMi` 显存硬限额”，禁用无故障隔离的裸 `MPS`**；
- [ ] **内部财务结算（Chargeback）强制按 `WCU`（未缓存输入 `1.0×`、缓存输入 `0.2×`、输出 `4.0×`）计费**，用价格杠杆引导各业务部门主动优化 Prompt 前缀缓存与输出长度。
