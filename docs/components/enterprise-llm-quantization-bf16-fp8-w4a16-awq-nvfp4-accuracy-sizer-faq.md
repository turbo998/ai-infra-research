# 企业级大模型量化精度与硬件选型算卡指南：`BF16/FP16` vs. `Block-Scaled W8A8 FP8` vs. `W4A16 AWQ/Marlin` vs. `Blackwell 原生 W4A4 NVFP4`（#797）

> **Language / 语言**: **简体中文** | [English](./enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-faq.en.md) · [📱 打开交互式 H5 精读与量化批次拐点沙盘](../h5/llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_llm_quantization_bf16_fp8_w4a16_awq_nvfp4_accuracy_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级大模型量化 BF16 vs Block-Scaled FP8 vs W4A16 AWQ vs Blackwell NVFP4 选型与算卡总览](../../assets/svg/enterprise-llm-quantization-bf16-fp8-w4a16-awq-nvfp4-accuracy-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：全精度 `BF16 / FP16` (`W16A16 KV16` · 16-bit 基线) | 方案 B：仅权重量化 `W4A16 AWQ / GPTQ` (`Marlin` 算子 · 4-bit 权重 + 16-bit 激活) | 方案 C：Hopper 硬件 `Block-Scaled W8A8 FP8` (`128×128` 块缩放 + `FP8 KV`) ✅ | 方案 D：Blackwell 原生 `W4A4 NVFP4` (`16-elem` 微块 `E2M1` + 敏感层 `FP8` 混合) 🚀 |
|---|---|---|---|---|
| **目标业务场景（可调基准）** | 生产部署 `70B Dense / 671B MoE` 承载 `1,200 QPS`（输入 `4,096` / 输出 `512`，要求代码/数学推理精度保持率 `≥ 99.0%`） | 单机显存受限或低并发实时助手（`Batch B ≤ 16`），追求单请求最快吐字速度 | Hopper (`H100 / H200`) 主力高并发生产池（`Batch B = 32..128`），兼顾无损精度与高吞吐 | Blackwell (`B200 / GB200 NVL72`) 新建高密度智算中心，追求单卡极致吞吐与最低单 Token 成本 |
| **模型权重显存 (`70B` / `671B`)** | `140 GB` / `1,342 GB`（`671B` 单台 8×H200 `1,128GB` 根本装不下，直接 OOM！） | **`35 GB` / `336 GB`**（权重砍至 `1/4`，单机 `4× 80GB` 即可装下 `671B`） | **`70 GB` / `671 GB`**（单台 `8× H200` 轻松装下满血 `671B` 并留出 `457GB` 跑大并发 KV） | **`35 GB` / `336 GB`**（比 `FP8` 再省一半显存，同时激活与 KV 全面壓至 `4/8-bit`） |
| **硬件 Tensor Core 峰值算力 (H200 / B200)** | `989 TFLOPS` (H200 BF16) | **仍受限于 `989 TFLOPS` (`BF16/FP16` Tensor Core)** + 寄存器实时反量化开销 | **`1,979 TFLOPS` (H200 FP8 Tensor Core · 算力翻倍 `2.0×`)** | **`4,500 TFLOPS` (B200) / `5,000 TFLOPS` (GB200 NVFP4 · 算力达 H200 BF16 的 `4.55×`)** |
| **低并发 (`B=8`) vs 高并发 (`B=96`) 解码 `ITL`** | `B=8`: `18.6 ms`<br/>`B=96`: `28.4 ms` | **`B=8`: `5.6 ms`（低并发最快，比 FP8 快 `1.75×`）**<br/>**`B=96`: `24.8 ms` ❌（高并发算力反噬，比 FP8 慢 `-42.7%`！）** | `B=8`: `9.8 ms`<br/>**`B=96`: `14.2 ms` ✅（Hopper 高并发冠军）** | **`B=8`: `3.8 ms`**<br/>**`B=96`: `6.4 ms` ✅（全批次绝对统治）** |
| **代码/数学基准精度保持率 (`LiveCodeBench / AIME`)** | `100.0%`（基准） | `97.6%`（纯通道级 `W4A16` 在长思维链数学题上有 `-2.4%` 退化） | **`99.8%`**（DeepSeek 细粒度 `128×128` 块缩放几乎完全无损） | **`99.4%`**（硬件 `16` 元素微块 `E2M1` + 首尾 2 层与 Router 保留 `FP8/BF16`） |
| **承载 `1,200 QPS` 所需集群与 3 年 TCO** | **`128× H200`（`$1,008.0万`）** | **`88× H200`（`$693.0万` · 高并发下受限于反量化算力瓶颈）** | **`64× H200`（`$504.0万` · 比 `BF16` 净省 `$504.0万 / -50.0%`）** | **`16× B200`（`$182.4万` · 比 `BF16` 净省 `$825.6万 / -81.9%`）** |

---

## 2. 灵魂拷问 Q&A：为什么 `W4A16 AWQ`（4-bit）在单人测试时飞快，一上高并发生产却比 `W8A8 FP8`（8-bit）慢了 42%？（Real-World Pain Points）

### Q1：同样是低比特量化，为什么 `W4A16`（仅权重量化）和 `W8A8 FP8` / `W4A4 NVFP4`（权重+激活双量化）在 Roofline 模型上存在一个“致命批次交叉点 $B_{\text{cross}} = 28$”？
这是企业在做量化选型时最常踩中的性能陷阱——**只看权重是 4-bit 还是 8-bit，却没看激活（Activation）喂给哪一种 Tensor Core 硬件单元计算**：

1. **`W4A16 AWQ / GPTQ`（4-bit 权重 + 16-bit 激活）的底层物理过程**：
   - 存储在 HBM 显存里的权重确实是 `4-bit`（`70B` 仅占 `35 GB`，搬运字节数比 `FP8` 少一半、比 `BF16` 少 `75%`）；
   - 但是！**GPU 上根本没有“4-bit 乘 16-bit”的原生硬件矩阵乘法指令**！因此，`Marlin` 等算子把 `4-bit` 权重从 HBM 读入寄存器后，必须先执行位运算解包与缩放（**On-the-Fly Dequantization**），将其还原成 `FP16/BF16`，然后再送入 **`FP16 Tensor Core`（H200 峰值仅 `989 TFLOPS`）** 与 `16-bit` 激活相乘！
2. **两阶段 Roofline 反转手算推导**：
   - **当并发批次很低时（$B \le 16$，处于 Memory-Bandwidth Bound 访存带宽受限区）**：
     Tensor Core 大量闲置，耗时 `100%` 取决于从 HBM 搬运权重的时间。`W4A16` 只需搬运 `35 GB` 权重（耗时 $\approx 35 / 4,000 = 8.75\text{ ms}$ 理论下界），因此在 $B=8$ 时 **`W4A16` (`5.6ms` TP=2) 比 `W8A8 FP8` (`9.8ms`) 快 `1.75×`**；
   - **当并发批次升高（或处于 Prefill 阶段，总活跃 Token 数 $M > 28$，进入 Compute-Bound 算力受限区）**：
     此时权重搬运时间已被多请求分摊，瓶颈转为 Tensor Core 算力与寄存器指令开销！`W8A8 FP8` 直接将 `8-bit` 权重与 `8-bit` 激活送入 **`FP8 Tensor Core`（峰值 `1,979 TFLOPS`，是 `FP16` 的整整 `2.0×`）** 且零反量化指令开销；而 `W4A16` 不仅被锁死在 `989 TFLOPS` 的 `FP16 Tensor Core` 上，还要额外消耗 `18%–25%` 的 ALU 周期做 `INT4 -> FP16` 寄存器反量化！
   - **实测拐点 $B_{\text{cross}} = 28$**：一旦单副本并发 Batch 超过 **`28`**（以及在所有长 Prompt Prefill 阶段），**`W8A8 FP8` 全面反超 `W4A16`**！在生产稳态高并发 $B=96$ 下，`W8A8 FP8` 的 `ITL` 为 **`14.2 ms`**，而 `W4A16` 劣化至 **`24.8 ms`（慢 `-42.7%`）**！

### Q2：Blackwell 的原生 `W4A4 NVFP4` 为什么既能避免 `W4A16` 的高并发算力崩塌，又能解决传统 `INT4` 的精度雪崩？
1. **硬件级原生 `W4A4` 张量核（`4,500–5,000 TFLOPS`）**：
   - Blackwell 第五代 Tensor Core 原生支持 **4-bit 浮点权重 × 4-bit 浮点激活（`NVFP4 E2M1`）** 的硬件矩阵乘累加，不需要像 `W4A16` 那样在寄存器里反量化回 `FP16`，因此在 $B=8$ 低并发下吃满 `4-bit` 显存带宽红利（`3.8ms` ITL），在 $B=96$ 高并发下更吃满 **`4.5 PFLOPS` 算力红利（`6.4ms` ITL，比 H200 FP8 快 `2.22×`）**！
2. **两级微块缩放（`Two-Level Micro-Block Scaling`）保住 `99.4%` 精度**：
   - 传统通道级（Per-Channel）`INT4` 将整行 `4,096` 个元素共用 1 个缩放因子，一旦出现单个激活离群值（Outlier），其余所有正常值都被迫下溢归零，导致数学与代码基准暴跌 `-5.9%`；
   - **`NVFP4`** 采用 **每 `16` 个连续元素共用 1 个 `FP8 (E4M3)` 局部缩放因子 + 全张量 `FP32` 全局缩放因子**，将离群值的污染半径死死限制在 `16` 个元素以内；再配合 **混合精度敏感层保护（将首尾各 `2` 层 Attention/MLP 与 MoE 路由门控网络 `Router Gate` 保持为 `FP8/BF16`）**，在 `LiveCodeBench` 与 `AIME` 上实现 **`99.4%` 的近无损精度**！

---

## 3. 企业大模型量化精度与硬件代际匹配决策流图（Reference Architecture）

```mermaid
flowchart TD
    subgraph Input["1. 企业量化选型输入约束"]
        A["目标硬件代际 (Hopper H100/H200 vs Blackwell B200/GB200)<br/>+ 业务并发水位 (低并发 B≤16 vs 高并发 B≥32) + 任务敏感度"]
    end

    subgraph Gate["2. 架构师三阶量化路由决策树"]
        B{"当前运行在什么 GPU 架构?"}
        A --> B
        B -- "Blackwell (B200 / GB200)" --> C1["首选：原生 W4A4 NVFP4 (16元素微块 E2M1)<br/>+ 首尾2层/Router保留 FP8 (精度 99.4% · 算力 4.5 PFLOPS)"]
        B -- "Hopper (H100 / H200) / MI300X" --> C2{"单副本平均并发 Batch B 与显存水位?"}
        C2 -- "高并发生产池 (B > 28) 或长文本 Prefill" --> D1["首选：Block-Scaled W8A8 FP8 (128x128 块缩放)<br/>吃满 1,979 TFLOPS FP8 Tensor Core · 精度 99.8%"]
        C2 -- "低并发边缘/单机受限 (B ≤ 16)" --> D2["可选：W4A16 AWQ (Marlin 算子)<br/>吃满 4-bit 权重显存带宽红利 (B=8 时 ITL 5.6ms)"]
    end

    subgraph Guard["3. 强制校准与敏感模块保护门禁 (Calibration Guardrails)"]
        E["1. 禁用朴素 Per-Tensor 静态 FP8：强制使用细粒度 1x128 激活 + 128x128 权重动态块缩放<br/>2. MoE 路由门控 (Router Logits) 与 RMSNorm 累加器 100% 强制锁死 FP32/BF16<br/>3. KV Cache 统一开启 Per-Head FP8 E4M3 量化 (显存减半，注意力吞吐 +38%)"]
    end

    C1 & D1 & D2 --> Guard

    style C1 fill:#ecfdf5,stroke:#059669,stroke-width:2px
    style D1 fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style Guard fill:#fef3c7,stroke:#d97706,stroke-width:2px
```

---

## 4. 四种量化格式全维度性能、精度与 3 年 TCO 对比矩阵（`1,200 QPS` · `70B/671B`）

| 评估指标 | 方案 A：`BF16 / FP16` (`W16A16`) | 方案 B：`W4A16 AWQ` (`Marlin` 核) | 方案 C：**`Block-Scaled W8A8 FP8` (H200)** ✅ | 方案 D：**`Native W4A4 NVFP4` (B200)** 🚀 |
|---|---|---|---|---|
| **每参数字节与 `671B` 权重显存** | `2.0 B`（`1,342 GB`） | `0.5 B`（`336 GB`） | **`1.0 B`（`671 GB`）** | **`0.56 B`（`376 GB` 含微块缩放因子）** |
| **匹配硬件与峰值 Tensor Core 算力** | H200（`989 TFLOPS`） | H200（`989 TFLOPS` FP16 核） | **H200（`1,979 TFLOPS` FP8 核）** | **B200（`4,500 TFLOPS` NVFP4 核）** |
| **低并发 (`B=8`) 解码 `P99 ITL`** | `18.6 ms` | **`5.6 ms`（Hopper 低并发最快）** | `9.8 ms` | **`3.8 ms`（全场最快）** |
| **高并发 (`B=96`) 解码 `P99 ITL`** | `28.4 ms` | `24.8 ms` ❌（反量化算力瓶颈） | **`14.2 ms` ✅（比 W4A16 快 `1.75×`）** | **`6.4 ms` ✅（比 H200 FP8 快 `2.22×`）** |
| **`4,096` Token Prefill 延迟 (`TTFT`)** | `310 ms` | `265 ms`（Prefill 无算力加速） | **`148 ms` ✅（FP8 算力翻倍）** | **`68 ms` ✅（NVFP4 算力 `4.5×`）** |
| **代码/数学推理精度保持率** | `100.0%` | `97.6%` | **`99.8%` ✅** | **`99.4%` ✅（含敏感层 FP8 保护）** |
| **承载 `1,200 QPS` 所需卡数与 3 年 TCO** | `128× H200`（`$1,008.0万`） | `88× H200`（`$693.0万`） | **`64× H200`（`$504.0万` · 省 `-50.0%`）** | **`16× B200`（`$182.4万` · 省 `-81.9%`）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 在 Hopper (`H100/H200`) 高并发池（$B > 28$）统一标准化为 `Block-Scaled W8A8 FP8` 而非 `W4A16`**：避免 `W4A16` 在高并发与长输入 Prefill 下因回退至 `FP16 Tensor Core` 造成 `-42.7%` 吞吐损失。
- [ ] **2. 严禁对 MoE 路由门控（`Router Gate`）与位置编码（`RoPE`）做低比特量化**：即使全网采用 `FP8` 或 `NVFP4`，MoE 路由器 Logits 与归一化层累加器必须保持 `FP32/BF16`，否则微小的舍入误差会导致 Token 选错专家引发精度坍塌。
- [ ] **3. 使用业务真实分布语料（含长代码、多步工具调用 JSON 与中英混排）做 `NVFP4 / AWQ` 校准**：严禁仅用英文 WikiText 校准后直接上生产，上线前必须跑通 `LiveCodeBench` 与业务 Golden Set 回归门禁（允许退化 `< 0.8%`）。
