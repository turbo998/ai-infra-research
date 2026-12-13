# 企业级硬件量化精度与吞吐权衡圣经（`BF16` vs. `128×128 Block-Scaled FP8` vs. `W4A16 AWQ` vs. `Blackwell NVFP4 / AMD MXFP4`）与反量化 `Batch=24` 反转点算卡指南（`#938`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-faq.en.md`)](enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#553`)**: **[打开 BF16 vs Block-FP8 vs W4A16 vs NVFP4 精度/吞吐矩阵与 Batch=24 反量化反转点 H5 沙盘](../h5/quantization-bf16-fp8-w4a16-nvfp4-crossover-938-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-sizer.html](../reports/enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-cards.html](../reports/enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-cards.html)**
> 🔗 **关联教程 (Related H5 Academy)**: [03 GPU 显存与性能水位](../h5-academy/03-gpu-sizing.html) · [05 并行与量化加速](../h5-academy/05-parallelism-acceleration.html) · [量化选型基础 (`#844`)](enterprise-quantization-bf16-fp8-w4a16-nvfp4-kv-calibration-tco-sizer-faq.md)

![Enterprise Quantization Selection & Batch=24 Crossover Sizer Summary](../../assets/svg/enterprise-quantization-bf16-fp8-w4a16-nvfp4-crossover-938-faq-summary.svg)

---

## 📌 一、核心结论速览（Executive Summary · 3 分钟读懂量化选型）

在部署 `DeepSeek-V3/R1 671B`、`Qwen3-235B` 或 `Llama-3.3-70B` 时，企业架构师常陷入两个极端误区：**要么过度保守坚持跑 `BF16`（导致 `671B` 权重高达 `1,342 GB`，连单台 `8× H200` `1,128 GB` 显存都塞不下，被迫跨两台机器切分耗费 `128× H200 = $9.22M`）；要么迷信“位数越低越快”，在 `H200` 高并发线上无脑用 `W4A16 AWQ (4-bit 权重)`，结果发现高并发吞吐居然比 `8-bit FP8` 慢了 `24%`！**

1. **揭秘 `Batch = 24` 反量化速度反转点：为什么高并发下 `8-bit (W8A8 FP8)` 比 `4-bit (W4A16 AWQ)` 快 `+31.6%`？**
   - **`W4A16 AWQ` 是“仅权重量化（Weight-Only INT4）”**：它的权重存为 `4-bit`（省一半 HBM 搬运时间），但激活值仍是 `16-bit FP16`！GPU 寄存器把 `INT4` 权重读进来后，**必须先在算子内部实时执行 `INT4 ➔ FP16` 反量化（Dequantization 指令开销），然后送入较慢的 `16-bit Tensor Core`（`H200 = 989 TFLOPS`）计算**；
   - **`W8A8 FP8` 是“权重与激活双 8-bit 硬件原生量化”**：权重和激活直接送入 **`8-bit FP8 Tensor Core`（`H200 = 1,979 TFLOPS`，算力翻倍！）且 0 反量化开销**；
   - **黄金分界线（`B_crossover = 24`）**：当并发极低（`Batch ≤ 16~24`，纯受限于 HBM 带宽）时，`W4A16` 靠少读一半权重比 `FP8` 快 `1.35×`；一旦进入生产中高并发（**`Batch > 24`**）或跑长 Prompt Prefill，`W8A8 Block-FP8` 凭借翻倍的 Tensor Core 算力与零反量化指令，**单卡吞吐反超 `W4A16` 达 `+31.6%`（比 `W4A16` 快，也就是 `W4A16` 比 `FP8` 慢 `-24%`）**！
2. **为什么早期“整张量 Per-Tensor FP8”会掉点，而 `DeepSeek 128×128 Block-Scaled FP8` 能做到 `99.8%` 无损精度？**
   - 大模型激活张量中常出现极少数数值高达 `1000+` 的离群通道（Outlier Channels）。若整个 $4096 \times 4096$ 矩阵共用 1 个缩放因子，所有正常小数值都会被挤压归零；
   - **`128×128` 细粒度分块缩放（激活按 `1×128` 向量块、权重按 `128×128` 瓦片块独立维护 `FP32` 缩放因子）** 将离群值严格关在极小的 `128` 维局部笼子里，在数学、代码与合同推理上保持 **`99.8%` 原始精度**，同时让单台 `8× H200 (1,128 GB)` 轻松装下满血 `671B (671 GB)`，在 `900 QPS` 下将集群从 `128× H200 ($9.22M)` 压至 **`48× H200 ($3.46M，3 年净省 $5.76M / -62.5%)`**！
3. **下一代 Blackwell `NVFP4`（与 AMD `MXFP4`）：双级微块缩放实现真 `W4A4` 原生硬件加速（`9,000 TFLOPS`，再省 `$6.48M`）**：
   - `Blackwell B200` 硬件原生支持 **`NVFP4`（每 `16` 个 `E2M1 4-bit` 元素共享 1 个 `FP8 E4M3` 微块缩放因子 + 全局 `FP32` 二级缩放）**，既有 4-bit 的减半显存带宽，又直接跑在 **`9,000 TFLOPS` 的 4-bit Tensor Core 上（无任何反量化回 16-bit 的惩罚！）**，仅需 **`24× B200 ($2.74M)`** 即可承接 `900 QPS`，比 `BF16` 净省 **`$6.48M (-70.3%)`**！

| 量化格式与硬件组合（`900 QPS @ 671B MoE`） | 权重与激活位宽 | 调用的 Tensor Core 峰值算力 | `671B` 权重显存占用 | 复杂数学/代码精度保持率 | 高并发 (`B=64`) 单卡吞吐 | 所需卡数与 3 年总 TCO |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`BF16 / FP16`（H200 基线）** | `W16A16` (2 Bytes) | `989 TFLOPS` (H200) | `1,342 GB`（单机装不下!） | `100.0%`（基准） | `720 tok/s/GPU` | `128× H200`（**`$9.22M`**） |
| **`W4A16 AWQ`（仅权重量化）** | `W4A16` (0.5B 权重) | `989 TFLOPS`（需反量化回 FP16!） | `336 GB` | `98.2%` | `1,420 tok/s/GPU` (`B>24` 受阻) | `64× H200`（`$4.61M`） |
| **✅ `128×128 Block-FP8`（H200 主力）** | **`W8A8` (`E4M3`)** | **`1,979 TFLOPS`（原生 8-bit 翻倍!）** | **`671 GB`（单机 8×H200 装下!）** | **`99.8%`（近乎无损）** | **`1,880 tok/s/GPU`（比 W4A16 快 32%）** | **`48× H200`（`$3.46M`，省 `$5.76M`）** |
| **🚀 `Blackwell NVFP4`（B200 旗舰）** | **`W4A4` (`E2M1` 微块)** | **`9,000 TFLOPS`（原生 4-bit 算力!）** | **`336 GB`** | **`99.4%`（16元素双级缩放）** | **`3,850 tok/s/GPU`** | **`24× B200`（`$2.74M`，省 `$6.48M`）** |

---

## 💬 二、架构师灵魂拷问与步步手算（Soul-Searching Q&A & Step-by-Step Math）

### Q1：为什么 `Batch ≤ 24` 时 `W4A16 AWQ` 更快，而 `Batch > 24`（以及整个 Prefill 阶段）`W8A8 FP8` 反而快 `31.6%`？怎么手算这个拐点？

1. **写出矩阵乘法单步耗时的“访存 + 反量化 + 算力”双下界公式**：
   $$T_{\text{step}}(B) = \max\left( \frac{M_{\text{weight}}}{\text{BW}_{\text{HBM}}} + B \cdot T_{\text{dequant}},\ \frac{2 \cdot B \cdot P_{\text{active}}}{\text{TFLOPS}_{\text{TC}}} \right)$$
   - **当 $B = 1 \sim 16$（纯访存受限区）**：算力项很小，第一项 $\frac{M_{\text{weight}}}{\text{BW}_{\text{HBM}}}$ 占主导。`W4A16` 的权重只有 `FP8` 的一半，所以单用户低并发下 `W4A16` 的 `TPOT` 更低；
   - **当 $B > 24$（以及 `Prefill` 输入 `I = 4,096` 时）**：计算项 $\frac{2 \cdot B \cdot P_{\text{active}}}{\text{TFLOPS}_{\text{TC}}}$ 与反量化寄存器开销 $B \cdot T_{\text{dequant}}$ 迅速超过访存时间！此时 `W4A16` 被迫跑在 `989 TFLOPS` 的 `FP16 Tensor Core` 上还要额外做位解包，而 `W8A8 FP8` 直接跑在 **`1,979 TFLOPS` 的 `8-bit Tensor Core`** 上，吞吐直接拉开 **`+31.6%`** 差距！

### Q2：把 KV Cache 也从 `BF16` 量化成 `FP8 E4M3` 安全吗？需要怎么校准？

1. **KV Cache 量化收益巨大（显存与跨机 PD 带宽直接减半）**：
   - 将 KV Cache 设为 `kv_cache_dtype = "fp8_e4m3"` 后，`70B GQA-8` 每词 KV 从 `327.68 KB` 降至 **`163.84 KB`**，单机可承载的 Little's Law 在途并发翻倍！
2. **两条安全铁律**：
   - **Key 张量具有强通道离群特征，必须采用 `Per-Head / Per-Token` 动态缩放因子校准**（用 512 条代表性业务语料导出 `kv_scale`），禁止无校准盲开默认 `scale=1.0`；
   - **对于 `DeepSeek 671B MLA`**：其低秩潜向量 $c_t^{KV}$ 配合原生 `FP8` 存储仅占 **`35.14 KB/tok`**，已在预训练/后训练阶段原生对齐，可直接生产开启。

---

## 🏗️ 三、四大硬件代际与业务并发下的量化选型决策树（Reference Architecture）

```mermaid
flowchart TB
    Start["企业大模型量化选型入口"] --> HW{"目标 GPU 架构代际?"}

    HW -->|"Blackwell (B200 / GB200) 或 AMD MI355X"| NVFP4["首选: 硬件原生 NVFP4 / MXFP4 (W4A4 微块双级缩放)<br/>9,000 TFLOPS 原生 4-bit 算力 · 99.4% 精度 · 24×B200 省 $6.48M"]

    HW -->|"Hopper (H100 / H200) · Ada (L40S) · AMD MI300X/MI325X"| Concurrency{"目标业务并发度与显存约束?"}

    Concurrency -->|"中高并发生产池 (Batch > 24) 或长文本 Prefill"| FP8["首选: 128×128 Block-Scaled W8A8 FP8 + FP8 KV<br/>调用 1,979 TFLOPS 8-bit Tensor Core · 99.8% 无损精度 · 单机 8×H200 装下 671B"]

    Concurrency -->|"单卡/少卡显存硬受限 且 极低并发 (Batch <= 24)"| AWQ["次选: W4A16 AWQ / Marlin Kernel<br/>节省 50% 权重显存 · 低并发 TPOT 提速 1.35×"]

    HW -->|"老一代 Ampere (A100 / A10G, 无原生 FP8 Tensor Core)"| A100["选 W4A16 Marlin 或 W8A8 SmoothQuant INT8"]
```

---

## ✅ 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **在 `H100 / H200 / L40S / MI300X / MI325X` 上全面废除生产默认跑 `BF16` 的习惯**，统一将主力基座切换为 **`128×128 Block-Scaled FP8`**（立省 `50%` 权重显存并激活 `2×` Tensor Core 算力）；
- [ ] **严禁在 `Batch > 24` 的高吞吐主力池或 Prefill 节点上使用 `W4A16 AWQ/GPTQ`**，避免寄存器反量化与 16-bit Tensor Core 降速 `-24%`；
- [ ] **若必须在少卡环境下用 `W4A16`，强制指定 `Marlin` 或 `Machete` 高性能反量化内核**，禁止回退到朴素 `ExLlamaV1` 慢核；
- [ ] **开启 `FP8 KV Cache` 前必须加载经过业务语料校准的 `kv_scale` 缩放因子**，并在 `500` 题黄金评测集（含财务数字、代码与长文检索）上核验精度波动 `< 0.3%`。
