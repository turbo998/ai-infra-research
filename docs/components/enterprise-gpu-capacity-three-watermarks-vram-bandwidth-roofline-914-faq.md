# 企业级大模型 GPU 容量估算（Sizer）“三道水位线”手算圣经：显存水位（权重 + `MHA / GQA / MLA` KV Cache + 运行时预留）、HBM 带宽水位（最低 `TPOT` 物理极限）与算力并发水位（`Roofline` 拐点）（`#914`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.en.md`)](enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#529`)**: **[打开三道水位线 GPU 容量估算、MHA/GQA/MLA 显存瀑布与 Roofline 交互沙盘 H5](../h5/gpu-capacity-three-watermarks-roofline-914-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-sizer.html](../reports/enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-cards.html](../reports/enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与 KV 带宽 (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.md) · [四大并行与加速 (`#912`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.md) · [6 册 H5 精学馆第 3 册](../h5-academy/03-gpu-sizing.html)

![Enterprise GPU Capacity Sizer Three-Watermark Bible Summary](../../assets/svg/enterprise-gpu-capacity-three-watermarks-vram-bandwidth-roofline-914-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟掌握算卡铁律）

当客户问架构师：**“我们要部署 `Llama-3.3-70B` 或 `DeepSeek-R1-671B`，支撑 `500 QPS`（平均 `8K` 输入 / `512` 输出），到底该采购多少张 `H200` 或 `B200`？”**
如果只用“模型参数量 ÷ 单卡显存”去拍脑袋，100% 会在上线当天遭遇 **并发 OOM 崩溃** 或 **生成速度（TPOT）慢到无法交互**！任何生产级 GPU 容量规划都必须同时算清 **“三道物理水位线”** 并取其最大值：
$$\boxed{N_{\text{GPU}} = \max\left( N_{\text{VRAM}},\ N_{\text{BW}},\ N_{\text{Compute}} \right)}$$

1. **第一道水位线：显存容量水位 $N_{\text{VRAM}}$（解决“装不装得下权重 + 在途并发 KV Cache”）**：
   $$M_{\text{total}} = M_{\text{weights}} + \underbrace{B_{\text{active}} \times S_{\text{seq}} \times \text{BytesPerToken}_{\text{KV}}}_{M_{\text{KV\_Cache}}} + M_{\text{runtime+act}} \le 0.88 \times N_{\text{VRAM}} \times M_{\text{GPU}}$$
   - **注意力架构决定 KV 显存生死（相差 `74.6 倍`！）**：
     - 传统 **`MHA`（`Llama-2-70B, FP16`）**：每 Token 高达 **`2,621.4 KB`**，`16K` 上下文单请求就要吃掉 **`42.9 GB`**；
     - 现代 **`GQA-8`（`Llama-3.3-70B, FP8 KV`）**：8 个 KV 头，每 Token 降至 **`163.84 KB`**（比 MHA 省 **`16×`**），`16K` 单请求仅 **`2.68 GB`**；
     - 潜在向量压缩 **`MLA`（`DeepSeek-V3/R1 671B, FP8 KV`）**：每层仅存 `576` 字节压缩向量，61 层每 Token 仅 **`35.14 KB`**（比 GQA-8 再省 **`4.66×`**，比 MHA 省 **`74.6×`**），`16K` 单请求仅 **`0.58 GB`**！
   - **MoE 显存铁律**：稀疏 MoE（如 `671B`）在算显存水位时必须按 **总参数 `671 GB (FP8)`** 计算，且每张卡必须预留 `8–12 GB` 给 CUDA Context、NCCL 通信缓冲与激活值，并保持 `<= 88%` 显存准入上限以防 PagedAttention 频繁触发 Recompute 抢占。
2. **第二道水位线：HBM 显存带宽水位 $N_{\text{BW}}$（解决“单请求生成速度 $1/\text{TPOT}$ 能不能跑进 SLA”）**：
   $$\text{TPOT}_{\text{min}} \approx \frac{P_{\text{active}} \times \text{Bytes}_w + B_{\text{batch}} \times S_{\text{seq}} \times \text{BytesPerToken}_{\text{KV}}}{N_{\text{TP}} \times \text{BW}_{\text{HBM}} \times \eta_{\text{bw}}} + T_{\text{comm\_TP}}$$
   - **MoE 带宽铁律**：与显存水位相反，MoE 在小并发 Decode 时每次只读取 **激活参数（`DeepSeek 671B` 仅读 `37 GB` 激活权重，比 `70B Dense` 的 `70 GB` 还要少一半！）**；
   - 以 `70B FP8 (70 GB)` 要求 `TPOT <= 12 ms` 为例：单张 `H100 (3.35 TB/s)` 读一遍权重需 `24.7 ms`（超标 `2×`），必须通过机内 **`TP = 4`（聚合 4 张 `H200` 达 `19.2 TB/s` 带宽）** 将 `TPOT` 压至 **`9.4 ms`（`106.4 tok/s`）**！
3. **第三道水位线：算力与并发吞吐水位 $N_{\text{Compute}}$（解决“峰值 `500 QPS` 会不会排队积压”）**：
   - 结合 **`75%` Prefix Cache 命中率** 削减重复 Prefill 算力后，`500 QPS @ 8K/512` 的三道水位线分别为 $\max(N_{\text{VRAM}}=24,\ N_{\text{BW}}=4,\ N_{\text{Compute}}=28) = \mathbf{28\times\text{H200}}$（3 年 TCO **`$2.02M`**，比粗放 BF16 估算的 `88× H200 / $6.34M` **省卡 `-68.2%`、净省 `$4.32M`**）！

| 评估维度（`500 QPS @ 8K in / 512 out` · `70B`） | ⛔ 粗放拍脑袋估算（`BF16 权重 + FP16 KV + 无缓存复用`） | ⚠️ 仅看权重显存（`1× H100 塞 70GB FP8`） | ✅ **三道水位线精算（`Block-FP8 + FP8 GQA-8 + 75% Prefix + TP=4`）** | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **每 Token KV Cache 占用** | `327.7 KB/tok`（`FP16 GQA-8`） / `2,621 KB`（`MHA`） | `163.8 KB/tok`（但仅剩 `4GB` 可用显存） | **`163.8 KB/tok`（`DeepSeek MLA` 更低至 `35.1 KB/tok`）** | **KV 显存压缩 `2×–74.6×`** |
| **水位线 ①：显存容量卡数 `N_VRAM`** | `88× H200` | 在途并发 `> 2` 即触发 OOM | **`24× H200`（含 `12%` 防抢占安全余量）** | **显存需求削减 `-72.7%`** |
| **水位线 ②：单流最低 `TPOT`（SLA `<= 12ms`）** | `18.6 ms` | `24.7 ms`（单卡带宽严重不足） | **`9.4 ms`（`TP=4` 聚合 `19.2 TB/s` HBM3e）** | **单流输出达 `106.4 tok/s`** |
| **水位线 ③：算力吞吐卡数 `N_Compute`（最终定容）** | `76× H200` | 队列无限积压超时 | **`28× H200`（取 $\max(24, 4, 28) = 28$）** | **省卡 `60` 张（`-68.2%`），3 年净省 `$4.32M`** |

---

## ❓ 二、架构师灵魂拷问（Q&A · 5 分钟手算任意模型与 GPU）

### Q1：为什么同样是 16K 上下文，`Llama-2-70B (MHA)`、`Llama-3.3-70B (GQA-8)` 和 `DeepSeek-R1-671B (MLA)` 的 KV Cache 显存差出几十倍？
请记住这条万能公式：
$$\text{KV}_{\text{per\_tok}} = \begin{cases} 2 \times L \times H_{\text{kv}} \times d_{\text{head}} \times \text{Bytes}_{\text{kv}}, & \text{MHA / GQA} \\ L \times \left(d_c + d_R\right) \times \text{Bytes}_{\text{kv}}, & \text{DeepSeek MLA } (d_c=512,\ d_R=64) \end{cases}$$
- **`Llama-2-70B (MHA, H_kv=64, FP16)`**：$2 \times 80 \times 64 \times 128 \times 2 = \mathbf{2,621,440\text{ Bytes/tok}}$（`100` 路 `16K` 并发光 KV 就要 **`4,295 GB`**，要 `32` 张 H200 才装得下 KV！）；
- **`Llama-3.3-70B (GQA-8, H_kv=8, FP8)`**：$2 \times 80 \times 8 \times 128 \times 1 = \mathbf{163,840\text{ Bytes/tok}}$（`100` 路 `16K` 并发仅需 **`268.4 GB`**，省 `16×`！）；
- **`DeepSeek-V3/R1 671B (MLA, L=61, FP8)`**：$61 \times (512 + 64) \times 1 = \mathbf{35,136\text{ Bytes/tok}}$（`100` 路 `16K` 并发仅需 **`57.6 GB`**，连半张 H200 都不到！）。

### Q2：什么是 GPU 的 `Roofline 拐点（Ridge Point）`？它如何指导架构师选型 `L40S / H100 / H200 / B200 / MI325X`？
- **定义**：硬件算力屋顶与显存带宽屋顶的交点称为 **算术强度拐点（Ridge Point）**：
  $$\text{Ridge Point (FLOPs/Byte)} = \frac{\text{Peak Tensor Core TFLOPS}}{\text{Peak HBM Bandwidth (TB/s)}}$$
- **主流 GPU 硬件参数与选型对照表**：

| GPU 型号 | 显存容量 | 显存带宽 (`TB/s`) | FP8 算力 (`TFLOPS`) | Roofline 拐点 (`FLOPs/B`) | 架构师最佳分工定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L40S** | `48 GB` GDDR6 | `0.86 TB/s` | `733 TFLOPS` | `852 FLOPs/B` | **专职跑 `7B/8B/14B` 小模型、Embedding/Reranker、安全护栏与 OCR** |
| **NVIDIA H100 SXM** | `80 GB` HBM3 | `3.35 TB/s` | `1,979 TFLOPS` | `591 FLOPs/B` | **算力与 H200 完全相同！最适合做 PD 分离中的专职 `Prefill` 池** |
| **NVIDIA H200 SXM** | `141 GB` HBM3e | `4.80 TB/s` | `1,979 TFLOPS` | `412 FLOPs/B` | **企业主力通吃卡：大显存 + 高带宽，专职 `Decode` 池与 `70B/671B` 主力** |
| **NVIDIA B200 / GB200** | `180–192 GB` HBM3e | `8.00 TB/s` | `4,500 TFLOPS` (`9,000` FP4) | `562 FLOPs/B` | **超高并发旗舰与 `1T+ MoE`（配合 `NVFP4` 与 `NVL72` 机柜铜背板）** |
| **AMD Instinct MI325X** | **`256 GB` HBM3e** | `6.00 TB/s` | `2,614 TFLOPS` | `436 FLOPs/B` | **单机显存怪兽：单台 8 卡（`2,048 GB`）即可整机装下 `671B MoE` 并留 `1TB` KV** |

---

## 🏗️ 三、三道水位线（VRAM / Bandwidth / Compute）决策流程图

```mermaid
flowchart TB
    Input["输入业务需求: 模型 (70B/405B/671B) · 峰值 QPS (500) · 上下文 (8K in / 512 out)<br/>目标 SLA: P99 TTFT <= 800ms · P99 TPOT <= 12ms"] --> W1

    subgraph W1["水位线 ①: 显存容量水位 (N_VRAM · 能不能装下?)"]
        V1["1. 权重显存 M_w = P_total × Bytes_w (70B FP8 = 70GB; 671B FP8 = 671GB)<br/>2. 在途并发 B_active = QPS × E2EL (Little's Law) ➔ 算 M_KV (区分 GQA 164KB vs MLA 35KB)<br/>3. 加上 8~12GB/卡 运行时预留，除以 88% 安全水位线 ➔ 得 N_VRAM = 24 张 H200"]
    end

    subgraph W2["水位线 ②: HBM 带宽水位 (N_BW · 单流 TPOT 够不够快?)"]
        V2["1. 单步搬运字节 = P_active × Bytes_w + B_batch × S × KV_tok (MoE 仅按 37B 激活参数算!)<br/>2. TPOT = 搬运字节 / (TP × BW_HBM × 0.78) + T_comm<br/>3. 为满足 TPOT <= 12ms，单副本至少需 TP=4 (聚合 19.2 TB/s 带宽 ➔ TPOT = 9.4ms)"]
    end

    subgraph W3["水位线 ③: 算力与吞吐水位 (N_Compute · 峰值 QPS 会不会排队?)"]
        V3["1. 扣减 75% Prefix Cache 命中后，单请求有效 FLOPs = 2 × P_active × (0.25 S_in + S_out)<br/>2. 集群总算力需求 = QPS × FLOPs_req / (TFLOPS_GPU × MFU)<br/>3. 按 TP=4 副本对齐向上取整 ➔ 得 N_Compute = 28 张 H200 (7 个 TP=4 副本)"]
    end

    W1 --> Final["最终采购/分配卡数: N_GPU = max(N_VRAM=24, N_BW=4, N_Compute=28) = 28× H200<br/>3 年 TCO = $2.02M (较粗放 BF16 的 88× H200 省下 60 张卡 / 净省 $4.32M)"]
    W2 --> Final
    W3 --> Final
```

---

## ✅ 四、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **算卡永远先列 `N_VRAM`、`N_BW`、`N_Compute` 三道式子再取 `max`**，严禁只拿模型权重除以 80GB；
- [ ] **MoE 模型严格区分 `P_total`（算显存容量）与 `P_active`（算 Decode 带宽与 Prefill FLOPs）**；
- [ ] **生产环境强制开启 `FP8 KV Cache`（`--kv-cache-dtype fp8_e4m3`）**，在不损精度前提下将可用并发槽位直接翻倍；
- [ ] **PagedAttention 显存利用率上限设为 `0.88–0.90`**，预留 `10%–12%` 缓冲消灭高并发下的 Recompute 抢占抖动。
