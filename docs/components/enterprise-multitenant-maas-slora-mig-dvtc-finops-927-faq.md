# 企业级多部门 `MaaS` 共池与百租户微调推理（`Multi-LoRA Serving`）：`独立 GPU 烟囱` vs. `vLLM V1 + S-LoRA 共享底座（120 适配器）+ 硬件 MIG 物理隔离 + dVTC 公平排队` 精算指南（`#927`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-multitenant-maas-slora-mig-dvtc-finops-927-faq.en.md`)](enterprise-multitenant-maas-slora-mig-dvtc-finops-927-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#542`)**: **[打开多部门 MaaS 共池、120-适配器 S-LoRA、硬件 MIG 与 dVTC 公平排队 H5 沙盘](../h5/multitenant-maas-slora-mig-dvtc-927-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-multitenant-maas-slora-mig-dvtc-finops-927-sizer.html](../reports/enterprise-multitenant-maas-slora-mig-dvtc-finops-927-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-multitenant-maas-slora-mig-dvtc-finops-927-cards.html](../reports/enterprise-multitenant-maas-slora-mig-dvtc-finops-927-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [AI Gateway 与 WCU 限流 (`#917`)](enterprise-ai-gateway-apim-envoy-gie-litellm-kong-higress-917-faq.md) · [三道水位线算卡 (`#914`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.md)

![Enterprise Multi-Tenant MaaS S-LoRA, MIG & dVTC Sizer Summary](../../assets/svg/enterprise-multitenant-maas-slora-mig-dvtc-finops-927-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟收口集团数十个部门的 GPU 烟囱）

当大型集团的 `45` 个业务部门（财务、法务、客服、研发、供应链等）各自微调了 **`120` 个垂域 `LoRA` 模型** 时，最常见的灾难是：**各部门把 LoRA 权重 `merge_and_unload()` 合并回 `72B` 基座模型，申请独立的 GPU 专池部署**——这不仅让 `120` 份基座权重白白吃掉 **`8,640 GB` 显存**，而且各部门独立烟囱的 24 小时平均利用率仅有 **`21.5%`**，累计浪费 **`144× H200`（`$10.37M`）**！

1. **显存破局：用 `vLLM V1 + S-LoRA` 统一分页共享基座将权重显存从 `8,640 GB` 压至 `608 GB`（削减 `-93.0%`）**：
   - **严禁合并 LoRA 权重！** 保持 `8` 个共享 `72B FP8` 基座副本常驻显存（共 `560 GB`），而 `120` 个未合并的 `LoRA` 适配器（每个仅 `320–400 MB`，合计仅 **`48 GB`**）常驻主机 Pinned DDR5 与 HBM 热缓存池；
   - 通过 `PCIe Gen5` 在 **`2.4 ms`** 内按需热切换 LoRA 适配器，并用定制算子将不同租户的 LoRA 增量（$\Delta y = x A B$）合并在同一个 Continuous Batch 中并行执行！
2. **隔离破局：什么时候用 `S-LoRA` 软共池、什么时候必须用硬件 `MIG (Multi-Instance GPU)`？**
   - **普通业务部门（占 `90%` 流量）**：进 **`32× H200` `S-LoRA` 共享池**，享受统计复用带来的 `89.2%` 超高利用率；
   - **高密/董事会/核心风控部门（要求物理级零侧信道与零故障传染）**：严禁使用共享故障域的软件 `MPS / Time-Slicing`（一个容器触发 CUDA OOM / Xid 会炸死同卡所有容器），而是划出 **`4× H200` 开启硬件级 `MIG`（如 `1g.18gb / 3g.71gb`）**，从流处理器（SM）、L2 缓存到显存控制器实现 **100% 硬件物理隔离（爆炸半径 `0%`）**！
3. **防饿死与分账破局：`dVTC`（解耦虚拟 Token 计数器）公平排队 + `WCU` 内部结算**：
   - 为每个租户维护虚拟服务计数器 $V_i \leftarrow V_i + \frac{0.2 T_{\text{cached}} + 1.0 T_{\text{in}} + 4.0 T_{\text{out}}}{w_i}$，调度器永远优先服务 $V_i$ 最小的租户，确保某部门突发跑万条批处理时，高优在线客服（P0）的 **`P99 TTFT` 依然稳定在 `230 ms`（对比 FIFO 排队的 `2,450 ms` 提速 `10.65×`）**，将集团总卡数从 `144× H200`（`$10.37M`）压至 **`36× H200`（`$2.59M`，3 年净省 `$7.78M / -75.0%`）**！

| 核心评估指标（`45` 个部门 · `120` 个微调模型 · `400 QPS`） | ⛔ 部门独立烟囱（合并权重各自占卡） | ⚠️ 纯软件 `Time-Slicing / MPS` + FIFO 队列 | ✅ **`32×H200 S-LoRA 共享池 + 4×H200 硬件 MIG + dVTC 公平队列`** | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **120 个模型总权重显存占用** | `8,640 GB`（120 份 72GB 重复基座） | `8,640 GB` | **`608 GB`（`560GB` 共享基座 + `48GB` LoRA，削减 `-93.0%`）** | **释放 `8,032 GB` HBM 空间装 KV** |
| **集群 24 小时平均利用率** | `21.5%`（各部门波峰错位闲置） | `54.0%` | **`89.2%`（45 部门跨时区/跨业务统计复用 + 潮汐回填）** | **硬件投资回报率提升 `4.15×`** |
| **邻居突发洪峰下 P0 租户 `P99 TTFT`** | `240 ms`（但浪费 4 倍显卡） | `2,450 ms`（被批处理大户饿死） | **`230 ms`（`dVTC` 加权虚拟计数器毫秒级优先插队）** | **零邻居干扰、零饿死** |
| **高密合规隔离爆炸半径** | 单实例 | `100%`（单容器 OOM 崩全卡） | **`0.0%`（`4× H200` 硬件 `MIG` 独立显存控制器与 SM）** | **满足金融/政企硬件级合规审计** |
| **所需 H200 规模与 3 年总 TCO** | `144× H200`（`$10.37M`） | `80× H200`（`$5.76M`） | **`36× H200`（`$2.59M`）** | **省卡 `108` 张（`-75.0%`），3 年净省 `$7.78M`** |

---

## 🏗️ 二、集团级多租户 `MaaS`（`S-LoRA` 共池 + 硬件 `MIG` + `dVTC` 调度）参考架构图

```mermaid
flowchart TB
    Tenants["集团 45 个业务部门请求 (400 QPS · 120 个微调 LoRA 模型)"] --> GW["统一 MaaS 网关: WCU 令牌桶配额 + dVTC 虚拟计数器打标<br/>V_i += (0.2×Cached_In + 1.0×Uncached_In + 4.0×Out) / Weight_i"]

    GW -->|"90% 常规部门流量 (按最小 V_i 公平优先调度)"| SLORA["主力共享池: 32× H200 (vLLM V1 + S-LoRA 统一分页)<br/>• 8 个 72B FP8 基座副本常驻显存 (560 GB)<br/>• 120 个未合并 LoRA 适配器 (48 GB) 2.4ms PCIe Gen5 按需热切<br/>• 24h 利用率 89.2% · P0 租户 P99 TTFT = 230 ms"]

    GW -->|"10% 董事会 / 核心财报 / 强监管隔离流量"| MIG["物理隔离池: 4× H200 开启硬件 MIG (如 28× 1g.18gb / 8× 3g.71gb)<br/>• 硬件级 SM、L2 Cache、HBM 内存通道与故障域完全物理切分<br/>• 0.0% 跨租户爆炸半径，通过金融级安全合规审计"]
```

---

## ✅ 三、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **禁止微调团队交付合并后的 `70GB` 整模型文件**：统一交付轻量 `safetensors` `LoRA` 权重包（`< 500 MB`），挂载至 `vLLM V1` 动态多 LoRA 池；
- [ ] **严格区分 GPU 切分技术边界**：生产多租户物理隔离一律用 **硬件 `MIG`**，仅在单租户内部多进程加速时使用 `CUDA MPS`；
- [ ] **实施 `dVTC` 加权虚拟 Token 公平队列与月底 `WCU` 部门分账单**，终结“免费大锅饭”导致的算力滥用。
