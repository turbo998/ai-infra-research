# 企业级大模型四大并行（`TP / PP / Attention DP / Expert EP`）与四大推理加速（`Speculative Decoding / Prefix Caching / Chunked Prefill / FP8-NVFP4`）在 Dense（`70B/405B`）与 MoE（`DeepSeek 671B`）上的黄金切分精算指南（`#912`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.en.md`)](enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#527`)**: **[打开 TP/PP/DP/EP 四大并行与推理加速黄金切分交互沙盘 H5](../h5/dense-moe-tp-pp-dp-ep-parallelism-912-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-sizer.html](../reports/enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-cards.html](../reports/enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [PD 分离与跨机 KV 带宽 (`#911`)](enterprise-pd-disaggregation-kv-rdma-dynamo-mooncake-911-faq.md) · [MoE EPLB 冗余均衡 (`#846`)](enterprise-moe-eplb-dynamic-expert-load-balancing-deepep-straggler-sizer-faq.md) · [6 册 H5 精学馆第 5 册](../h5-academy/05-parallelism-acceleration.html)

![Enterprise LLM Parallelism & Acceleration Matrix Summary](../../assets/svg/enterprise-dense-moe-tp-pp-dp-ep-parallelism-acceleration-912-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟看懂四大并行与四大加速）

企业在部署 `70B/405B Dense` 或 `DeepSeek-V3/R1 671B MoE` 时，最容易掉进两个致命误区：**① 把所有跨机 GPU 硬绑成一个巨大的张量并行域（如跨两台 8 卡机跑 `TP=16`）；② 对 `671B MoE` 沿用稠密模型的纯 `TP` 切分，或者在高并发下盲目全开 `W4A16` 与投机解码**。

1. **四大并行方式（`TP` / `PP` / `DP` / `EP`）的本质分工与物理红线**：
   - **`TP`（张量并行 Tensor Parallelism）：专救“单请求延迟（`TTFT` / `TPOT`）”与“单机显存不足”**。它将每一层的矩阵按列/行切到 $T$ 张卡上并行计算并共享 HBM 带宽，但代价是**每生成 `1` 个 Token 必须执行 $2 \times L$ 次 `All-Reduce` 同步规约**（`80` 层模型每步同步 `160` 次！）。**铁律：`TP` 必须严格锁死在机内 `NVLink/NVSwitch` 域（`TP <= 8`）或 `NVL72` 机柜铜背板内！一旦跨机走 RoCEv2/IB 跑 `TP=16`，`160` 次网络往返延迟会把 `TPOT` 从 `11.8 ms` 拉爆至 `46.5 ms`（慢 `3.94×`）！**
   - **`PP`（流水线并行 Pipeline Parallelism）：专救“跨机超大 Dense 模型装不下”**。将 `80` 层切成前 `40` 层在机器 1、后 `40` 层在机器 2，每步跨机只传 `1` 次极小的层间激活值（几百 KB，通信量比 TP 小 `98%`）。但它**不能降低单请求延迟**，且微批不足时有流水线气泡（Bubble）。
   - **`DP`（数据并行 / Attention DP）：专救“集群高并发 `QPS` 扩展”**。多个独立副本（或在 MoE 中每张卡独立跑自己的 `MLA Attention`），副本间 **零通信开销**，吞吐随卡数 `100%` 线性增长。
   - **`EP`（专家并行 Expert Parallelism）：稀疏 `MoE`（如 `DeepSeek 671B`）的唯一正解**。将每层 `256` 个路由专家整块分布在 $E$ 张卡上（每卡放 $256/E$ 个完整大专家，避免纯 TP 把专家切碎导致矩阵过扁算力利用率崩溃），通过 **`DeepEP` 双微批乒乓（Ping-Pong）异步 `All-to-All` 通信** 把跨机网络耗时 100% 隐藏在计算背后，使 `671B MoE` 单卡吞吐从跨机纯 TP 的 `420 tok/s/GPU` 飙升 **`4.48×` 至 `1,880 tok/s/GPU`**！
2. **四大推理加速技术的靶点与“两大关断拐点”**：
   - **`Prefix Caching`（前缀缓存）**：只降 **`TTFT`**（复用共享前缀 KV，省去重复 Prefill 计算），不降 `TPOT`；
   - **`Speculative Decoding`（投机解码：原生 `MTP` / `EAGLE-3` / `PLD`）**：只降 **`TPOT`**（用空闲算力一次验证多个词，提速 `1.8×–2.5×`）。**黄金关断线：`Batch <= 48` 时开启；当并发 `Batch > 48` 算力已饱和时必须自动关闭（否则浪费算力反降系统总 TPS）！**
   - **`Block-FP8 / W4A16 AWQ / NVFP4` 量化**：同时救显存、带宽（`TPOT`）与算力（`TTFT`）。**黄金拐点：单用户/低并发（`Batch <= 24`）可用 `W4A16 AWQ` 省显存；高并发生产（`Batch > 24`）必须选硬件原生 `W8A8 Block-FP8` 或 Blackwell `NVFP4`**（因为 `W4A16` 在高并发下要把权重实时反量化回 FP16 跑 16-bit Tensor Core，比原生 8-bit FP8 慢 `24%`！）。

| 并行 / 加速技术 | 核心解决什么瓶颈？ | 改善哪项用户指标？ | 通信或算力代价 | 架构师生产黄金红线（Golden Rule） |
| :--- | :--- | :--- | :--- | :--- |
| **`TP`（张量并行）** | 单卡显存装不下、单卡 HBM 带宽不够快 | 显著降低 **`TTFT` & `TPOT`** | 每 Token **$2L$ 次 `All-Reduce`**（极重！） | **锁死机内 `NVLink (TP <= 8)`**，严禁跨普通以太网/IB 跑 TP |
| **`PP`（流水线并行）** | 单机 8 卡装不下超大 Dense 模型 | 仅扩显存容量（**不降单流延迟**） | 每 Stage 仅 1 次小激活点对点传输，但有 **气泡（Bubble）** | 仅用于跨机 Dense（如 `2×8卡 H100 跑 405B BF16：TP=8, PP=2`） |
| **`DP`（数据/注意力并行）** | 单副本 QPS 吞吐触顶 | 线性倍增 **集群总 `TPS / TPM / QPS`** | **0 跨卡推理通信** | 凡单机/单组能装下，优先扩 `DP`；MoE 的 Attention 层必用 `Attention DP` |
| **`EP`（专家并行）** | MoE 专家权重极大（671B）但每次只激活 Top-8 | 倍增 **MoE 单卡 `TPS` 与 `MFU`** | 每层 **2 次 `All-to-All`**（Dispatch + Combine） | 必配 **`Attention DP + Expert EP` + `DeepEP` 双微批重叠 + `EPLB` 热门专家冗余** |
| **`Speculative Decoding`（MTP/EAGLE-3）** | Decode 阶段算力大量闲置、被 HBM 带宽卡脖子 | 单流 **`TPOT` 提速 `1.8×–2.5×`** | 每次多验证 $K=2\text{–}4$ 个候选词的算力开销 | **`Batch <= 48` 交互池强制开启；`Batch > 48` 满载时自动熔断旁路** |
| **`Prefix Caching`（RadixAttention）** | 多轮对话/RAG 反复重算相同 System Prompt | **`TTFT` 提速 `3×–10×`**，省 Prefill 卡 | 需占 HBM / Host DDR5 缓存池空间 | 网关必须开启 **KV 感知粘性路由**（避免轮询打散缓存） |
| **`Block-FP8 / W4A16 / NVFP4` 量化** | BF16 权重与 KV 显存翻倍、带宽减半 | 同时改善 **显存、`TTFT` 与 `TPOT`** | `W4A16` 有实时反量化算子开销 | **`Batch > 24` 高并发首选 `W8A8 Block-FP8` / `NVFP4`**；仅 `Batch <= 24` 选 `W4A16` |

---

## ❓ 二、架构师灵魂拷问（Q&A · 彻底吃透 Dense vs. MoE 切分手算）

### Q1：为什么绝对禁止跨机器（跨 RoCEv2 / IB 网卡）跑 `TP=16`，哪怕是 400GbE 网卡也不行？
我们用一条极简公式算清每生成一个 Token 的通信税 $T_{\text{comm\_TP}}$：
$$T_{\text{comm\_TP}} = 2 \times L \times \left( \alpha_{\text{lat}} + \frac{B \times d_{\text{model}} \times \text{Bytes}}{\text{BW}_{\text{bus}}} \right)$$
- **机内 `TP=8`（走 `900 GB/s` NVSwitch，单跳延迟 $\alpha \approx 1.5\ \mu\text{s}$）**：
  - `80` 层模型共 `160` 次 `All-Reduce`，总通信耗时仅 **$160 \times 4.5\ \mu\text{s} \approx \mathbf{0.72\text{ ms}}$**（占 `11.8 ms` TPOT 的 `6%`，几乎无感）；
- **跨机 `TP=16`（跨 `400GbE RoCEv2`，协议栈+交换机+尾延迟抖动使每次跨机小包同步有效耗时达 `180–220 μs`）**：
  - 每出 1 个词都要跨网卡同步 `160` 次，光网络同步就白白耗掉 **$160 \times 210\ \mu\text{s} = \mathbf{33.6\text{ ms}}$**！直接把 `TPOT` 从 `11.8 ms` 拖慢到 **`46.5 ms`（慢 `3.94×`）**！

### Q2：部署满血 `DeepSeek-V3/R1 671B MoE`，为什么用“`Attention DP + Expert EP`”比纯 `TP` 快 `4.48 倍`？
- **如果错误使用纯 `TP=16`**：
  - `DeepSeek 671B` 每层有 `256` 个路由专家，每个专家的中间层维度原本只有 `2,048`。如果用 `TP=16` 再把每个专家切 16 份，每张卡上的专家矩阵维度只剩 **`2048 / 16 = 128`**！在 GPU Tensor Core 上，矩阵窄到 `128` 维根本喂不饱算力单元（算力利用率跌破 `12%`），而且还要承受跨机 `All-Reduce`；
- **正确架构（`Attention DP=16 × Expert EP=16` + `DeepEP`）**：
  1. **Attention 层走 `DP=16`**：因为 DeepSeek 采用了极度轻量的 `MLA`（KV Cache 小 `4.66×`），每张卡各自独立处理不同用户的 Attention，**0 跨卡通信**；
  2. **MoE 专家层走 `EP=16`**：`256` 个专家不切碎，每张卡完整托管 $256 / 16 = 16$ 个完整专家（保持 `2,048` 维高效率矩阵乘），再通过 **`DeepEP` 双微批乒乓调度（Microbatch A 在做跨卡 `All-to-All` 收发时，GPU 正在满载算 Microbatch B 的 MLA/FFN）**，将单卡吞吐拉升至 **`1,880 tok/s/GPU`（提升 `4.48×`）**！

---

## 🏗️ 三、三大标杆模型（70B / 405B / 671B MoE）黄金并行切分架构图

```mermaid
flowchart TB
    subgraph Dense70B["场景 A: Llama-3.3-70B / Qwen2.5-72B (Dense · FP8 权重 70GB)"]
        D70["黄金切分: 机内 TP=4 (NVLink) × 跨实例 DP=N<br/>• 4× H200/H100 为 1 个独立副本 (564GB/320GB HBM)<br/>• 单副本装下 70GB 权重 + 350GB KV Cache，副本间 0 通信<br/>• 加速组合: Prefix Caching + EAGLE-3 (B<=48) ➔ P99 TPOT 9.2ms"]
    end

    subgraph Dense405B["场景 B: Llama-3.1-405B (超大 Dense · FP8 权重 405GB)"]
        D405["黄金切分: 单机 8× H200 (1,128GB) 跑 TP=8, PP=1<br/>• 1 台 8×H200 即可整机装下 405GB FP8 权重 + 600GB KV，消除跨机 PP 气泡!<br/>• 若仅有 80GB H100 (单机 640GB 紧巴): 采用 2 机 TP=8 (机内 NVLink) × PP=2 (跨机 RDMA)"]
    end

    subgraph MoE671B["场景 C: DeepSeek-V3 / R1 671B (稀疏 MoE · 激活 37B · FP8 权重 671GB)"]
        M671["黄金切分: PD 分离 + Attention DP × Expert EP + DeepEP + 原生 MTP<br/>• 紧凑起步 (中低并发): 单机 8× MI325X (2TB) 或 双机 16× H200 (2.25TB, EP=16)<br/>• 高吞吐生产: Prefill (TP=4, DP/EP=8) + Decode (Attention DP=32, EP=32 + EPLB 冗余专家)<br/>• 加速组合: MLA FP8 KV + DeepEP 双微批隐藏 All-to-All + 原生 MTP (提速 1.9×)"]
    end

    Dense70B --> Summary["全集群收益 (600 QPS 混合模型底座):<br/>从盲目跨机 TP=16 的 96× H200 ($6.91M) 缩至 32× H200 ($2.30M，3年净省 $4.61M / -66.7%)"]
    Dense405B --> Summary
    MoE671B --> Summary
```

---

## ✅ 四、生产落地核对清单（SA Pre-Production Checklist）

- [ ] **严守 `TP <= 8` 机内 NVLink 边界**：除 `GB200 NVL72` 机柜级铜背板外，绝不跨以太网/IB 节点配置 `TP > 8`；
- [ ] **MoE 模型强制启用 `Attention DP + Expert EP`（`--enable-expert-parallel`）与 `EPLB` 动态专家负载均衡**；
- [ ] **生产高并发池（`Batch > 24`）统一采用硬件原生 `W8A8 Block-FP8` 或 `NVFP4`**，避开 `W4A16` 高并发反量化算力倒挂；
- [ ] **为投机解码（`MTP / EAGLE-3`）配置动态并发阈值（`max_speculative_batch_size = 48`）**，高负载时自动无感降级为标准自回归以保峰值总吞吐。
