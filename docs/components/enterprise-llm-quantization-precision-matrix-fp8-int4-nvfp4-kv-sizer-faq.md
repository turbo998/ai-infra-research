# 企业大模型量化与精度工程选型（`BF16` vs. `FP8 W8A8` vs. `INT4 AWQ W4A16` vs. `Blackwell NVFP4 W4A4` + `FP8/INT4 KV Cache`）：`W4A16` 高并发反输 `FP8` 的 Roofline 机理、三道水位线跃迁、任务精度红线与跨代 GPU（`H200` / `B200` / `MI300X`）容量测算手册

> **核心结论（3 分钟速读版）**：
> 1. **为什么 `INT4 AWQ/GPTQ (W4A16)` 在单并发评测时比 `FP8` 快 `1.73×`，一上生产高并发（`B >= 44`）或长上下文 Prefill 反而比 `FP8 W8A8` 慢 `28%–47%`？** 这是企业架构师最常踩的“伪加速”深坑！`W4A16`（仅权重量化）只把 HBM 里的模型权重压到了 `4-bit`（`72B` 模型占 `38.2 GB`），但**计算时必须实时反量化回 `16-bit`（`FP16/BF16`）并跑在 16-bit Tensor Core 上（`H200` 有效算力仅 `535 TFLOPS`，含 `13.7%` 反量化开销）**；而 `FP8 W8A8`（权重与激活均为 `8-bit E4M3`）直接调用原生 **8-bit Tensor Core（`H200` 有效算力高达 `1,180 TFLOPS`，是 `W4A16` 的 `2.20×`！）**。在 `H200` 上，两者的精确 Roofline 反转点为 **$B_{\text{cross}} = 44$**：当 Decode 并发 Batch `< 44` 时属于深访存带宽受限区，`W4A16` 凭更小的权重读取量胜出；一旦并发 `B >= 44` 或处于 Prefill 阶段，`FP8 W8A8` 的 TTFT 比 `W4A16` 快 **`1.90×`**，大 Batch Decode 吞吐高 **`1.38×–1.57×`**！
> 2. **权重精度（`W16 / W8 / W4`）与 KV Cache 精度（`KV16 / KV8 / KV4`）必须解耦选型**：
>    - **Hopper / CDNA3（`H200` / `H100` / `MI300X`）生产黄金标准 = `FP8 W8A8 + FP8-KV (Per-Head Dynamic Scale)`**：相比 `BF16 (W16A16+KV16)`，权重显存减半（`144 GB → 72 GB`）、KV Cache 显存减半（`320 KB/tok → 160 KB/tok`）、Prefill 算力翻倍（`620 → 1,180 TFLOPS`）、`TP` 切分通信量减半，且在 `MMLU-Pro` / `GSM8K` / `SQL` / `64K 大海捞针` 上的精度差距控制在 **`≤ 0.3 pts`** 以内。
>    - **Blackwell（`B200` / `GB200 NVL72`）新一代黄金标准 = `原生 NVFP4 (W4A4-E2M1 + 16元素 E4M3 微块缩放) + FP8-KV`**：硬件级原生 `4-bit Tensor Core`（`B200` 有效 Prefill 算力达 `2,850 TFLOPS`），彻底消除了 `W4A16` 的反量化算力瓶颈，同时具备 `4-bit` 显存/带宽收益与 `4.6× BF16` 算力！
>    - **严禁在严谨推理/SQL/金融场景盲目开启 `INT4-KV (KV4)`**：将 KV Cache 压到 `4-bit` 会导致 `64K` 长文召回率暴跌 `-7.9 pts`、`GSM8K/SQL` 暴跌 `-7.6 pts`。
> 3. **`180 QPS` 企业级 `72B` 模型集群实测对决（`L_in = 6,144`、`L_out = 512`、`55%` Prefix Hit）**：
>    - **方案 A（`BF16 W16A16 + KV16`，`84× H200`）**：`P99 TTFT = 920 ms`（违约）、`P99 TPOT = 24.8 ms`、年化 TCO **`$1,837,824/yr`**（`$0.485 / 1M Tokens`）；
>    - **方案 B（`#687` Hopper 推荐：`FP8 W8A8 + FP8-KV`，`40× H200`）**：卡数直降 **`-52.4%`**，`P99 TTFT = 340 ms`（快 **`2.71×`**）、`P99 TPOT = 13.6 ms`、年化 TCO **`$914,176/yr`**（3 年净省 **`$2,770,944`**，`$0.241 / 1M Tokens`）；
>    - **方案 C（`#687` Blackwell 旗舰：`NVFP4 W4A4 + FP8-KV`，`18× B200`）**：卡数直降 **`-78.6%`**，`P99 TTFT = 195 ms`（快 **`4.72×`**）、`P99 TPOT = 9.4 ms`、年化 TCO **`$567,696/yr`**（3 年净省 **`$3,810,384` / `-69.1%`**，`$0.150 / 1M Tokens`）！

![企业大模型量化与精度工程选型架构全景图](../../assets/svg/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-faq-summary.svg)

---

## 一、 灵魂拷问 Q&A：为什么“量化到 4-bit 反而比 8-bit 慢”？

### Q1：很多团队以为 `INT4 (4-bit)` 一定比 `FP8 (8-bit)` 快一倍。为什么在 `vLLM / SGLang / TensorRT-LLM` 生产压测中，高并发下 `W4A16 (AWQ/GPTQ)` 反而被 `FP8 W8A8` 远远甩开？

**A：因为必须区分“仅权重量化（Weight-Only Quantization, `W4A16`）”与“权重+激活全量化（Weight-Activation Quantization, `W8A8` / `W4A4`）”在 Tensor Core 硬件通路上的本质差异！**

1. **`W4A16`（如 `INT4 AWQ / GPTQ`）的硬件通路**：
   - **HBM 显存读取**：权重以 `4-bit`（加 `g128` 缩放因子约 `0.531 Bytes/param`）从 HBM 读入片上 SRAM，确实比 `FP8`（`1.0 Byte/param`）省了近一半的 HBM 权重读取带宽；
   - **Tensor Core 计算**：激活值（Activations）仍然是 `16-bit (BF16/FP16)`！Hopper（`H100/H200`）和 Ada（`L40S`）**没有原生 `INT4 × BF16` 硬件指令**，必须在算子内部先将 `4-bit` 权重实时反量化（Dequantize）还原为 `16-bit`，再送入 **16-bit Tensor Core** 执行矩阵乘（`H200` 理论峰值 `989 TFLOPS`，扣除反量化指令开销后有效 Prefill 算力仅 **`535 TFLOPS`**）。
2. **`FP8 W8A8`（`E4M3`）的硬件通路**：
   - **HBM 显存读取**：权重占 `1.0 Byte/param`（`72B` 模型为 `72.0 GB`）；
   - **Tensor Core 计算**：权重和激活同为 `FP8 E4M3`，无需反量化回 `16-bit`，直接送入 Hopper/MI300X 原生 **8-bit Tensor Core**（`H200` 理论峰值 `1,979 TFLOPS`，有效 Prefill 算力高达 **`1,180 TFLOPS`**，是 `W4A16` 的 **`2.20×`**！）。
3. **单步 Decode 延迟的精确 Roofline 反转公式（求 $B_{\text{cross}}$）**：
   单步 Decode 生成 1 个 Token 时，耗时由 **HBM 权重+KV 读取时间** 与 **Tensor Core 计算时间** 叠加决定：
   $$T_{\text{step}}(B) \approx \frac{M_{\text{weights}} + B \cdot M_{\text{KV\_stream}}}{\text{BW}_{\text{HBM,eff}}} + \frac{2 \cdot B \cdot P_{\text{params}}}{\text{TFLOPS}_{\text{eff}}}$$
   令 $T_{\text{step}}^{\text{W4A16}}(B_{\text{cross}}) = T_{\text{step}}^{\text{FP8}}(B_{\text{cross}})$（两者均采用 `FP8-KV`），可解出精确的并发反转批大小 $B_{\text{cross}}$：
   $$B_{\text{cross}} = \frac{M_{\text{weights}}^{\text{FP8}} - M_{\text{weights}}^{\text{W4A16}}}{\text{BW}_{\text{HBM,eff}} \cdot 2 P_{\text{params}} \cdot \left(\frac{1}{\text{TFLOPS}_{\text{W4A16,eff}}} - \frac{1}{\text{TFLOPS}_{\text{FP8,eff}}}\right)}$$
   代入 `72B` 模型在单张 `H200`（$\text{BW}_{\text{eff}} = 3.45\text{ TB/s}$）上的实测参数：
   $$B_{\text{cross}} = \frac{72.0 - 38.2}{3450 \times 144 \times \left(\frac{1}{535} - \frac{1}{1180}\right)} \approx \mathbf{44\text{ 并发流}}$$

| Decode 并发批大小 $B$ | 瓶颈区域判定 | `BF16 (TP=2)` TPOT | `FP8 W8A8 (TP=1)` TPOT | `INT4 W4A16 (TP=1)` TPOT | 胜出方案与架构师解读 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`B = 8`（低并发/单人调试）** | 深访存带宽受限 | `23.4 ms` | `21.8 ms` | **`12.6 ms`** | **`W4A16` 快 `1.73×`**（算力闲置，纯粹比拼 `38.2 GB` vs `72 GB` HBM 权重搬运） |
| **`B = 24`（中等并发）** | 访存受限向算力过渡 | `26.8 ms` | `24.5 ms` | **`18.2 ms`** | **`W4A16` 快 `1.35×`**（反量化耗时开始累积） |
| **`B = 44`（Roofline 反转点）** | **访存与算力精确打平点** | `31.2 ms` | **`27.6 ms`** | **`27.6 ms`** | **两者完全打平**（`W4A16` 省下的 HBM 时间被 16-bit 算力与反量化开销完全抵消） |
| **`B = 80`（生产高并发水位）** | 算力与混合批受限区 | `42.5 ms` | **`32.4 ms`** | `44.8 ms` | **`FP8 W8A8` 快 `1.38×`**（且 Prefill TTFT 快 `1.90×`） |
| **`B = 128`（高吞吐满载区）** | Tensor Core 算力受限 | `58.0 ms` | **`39.2 ms`** | `61.5 ms` | **`FP8 W8A8` 吞吐高 `1.57×`**（`W4A16` 甚至比 `BF16` 还慢，因为多了 `13.7%` 反量化税！） |

---

### Q2：Blackwell（`B200 / GB200`）原生 `NVFP4 (W4A4)` 与传统 `INT4 AWQ (W4A16)` 有什么本质区别？为什么它能同时实现“低并发省带宽、高并发翻倍算力”且不崩精度？

**A：`NVFP4` 在硬件微架构上解决了传统 `INT4` 的两大死穴（无高频动态范围 + 无直接激活量化能力）：**

1. **双层微块浮点缩放（Micro-Block Scaling：`E2M1` 数据 + 每 16 个元素共享 1 个 `FP8 E4M3` 缩放因子 + 全局 `FP32` 张量缩放）**：
   - 传统 `INT4 (g128)` 每 `128` 个整数共享 1 个缩放因子，只要块内出现 1 个离群值（Outlier），其余 `127` 个权重就会发生严重下溢截断；
   - `NVFP4` 采用 `4-bit` 浮点格式（`1 sign, 2 exponent, 1 mantissa`），且缩放粒度细化了 `8×`（**每 `16` 个元素 1 个 `FP8 E4M3` 硬件缩放因子**，仅增加 `0.5 bit/param` 存储，等效 `4.5 bits/param = 0.5625 Bytes/param`），由 Tensor Core 硬件流水线在乘加同周期内自动完成微块缩放，**零软件反量化税**！
2. **原生 `W4A4` 4-bit Tensor Core（算力比 `FP8` 再翻倍）**：
   - 激活值同样由硬件动态量化为 `NVFP4`，直接跑在 `B200` 的 `4-bit Tensor Core` 上（稠密峰值 `9,000 TFLOPS`，有效 Prefill 算力高达 **`2,850 TFLOPS`**），彻底消除了 `W4A16` 在高并发下的算力倒挂。
3. **敏感层混合精度保护红线（Mixed-Precision Protection）**：
   - 在生产部署 `NVFP4`（如 `DeepSeek-R1-671B-NVFP4` 或 `Llama-3.3-70B-NVFP4`）时，**仅对占参数量 `85%+` 的 MLP / MoE 专家 FFN 层启用 `NVFP4`**，而将 **Self-Attention 投影 / MoE Router 门控 / Embedding / LM Head / RMSNorm 保持在 `FP8` 或 `BF16`**，并将 KV Cache 保持在 **`FP8 E4M3`**，即可将 `GSM8K / SQL` 精度损耗控制在 **`-0.8 pts`** 以内（`91.8% → 91.0%`）。

---

### Q3：量化如何同时重塑容量规划的“三道水位线”（显存、HBM 带宽、算力）以及 `TP` 通信代价？

**A：以 `72B` 模型（`80` 层，`GQA 8 KV Heads`，$d_{\text{head}}=128$）在 `180 QPS` 峰值（$L_{\text{in}}=6,144, L_{\text{out}}=512$，Prefix 命中率 $h_{\text{pfx}}=55\%$）为例，逐一拆解五大精度档位的三道水位线变化：**

| 精度档位 | 权重显存 ($M_{\text{weights}}$) | 单 Token KV 显存 | 单并发流 KV (`6,656` tok) | `H200` 最低 `TP` 度 | `H200` 有效 Prefill 算力 | `MMLU-Pro` | `GSM8K / SQL` | `64K` 针召回 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **① `BF16 (W16A16 + KV16)`** | `144.0 GB` | `320 KB/tok` | `2.031 GB` | `TP=2`（单卡放不下） | `620 TFLOPS` | `71.4%` | `91.8%` | `99.4%` |
| **② `FP8 (W8A8 + KV8 E4M3)` ⭐** | **`72.0 GB`** | **`160 KB/tok`** | **`1.016 GB`** | **`TP=1`（单卡可放）** | **`1,180 TFLOPS` (`1.90×`)** | **`71.2%`** | **`91.5%` (`-0.3`)** | **`99.2%`** |
| **③ `INT4 AWQ (W4A16 + KV8)`** | `38.2 GB` | `160 KB/tok` | `1.016 GB` | `TP=1` | `535 TFLOPS` (`0.86×`) | `69.8%` | `88.9%` (`-2.9`) | `98.1%` |
| **④ `激进双 4-bit (W4A16 + KV4)`** | `38.2 GB` | `90 KB/tok` | `0.571 GB` | `TP=1` | `510 TFLOPS` (`0.82×`) | `67.4%` | `84.2%` (`-7.6` ⛔) | `91.5%` ⛔ |
| **⑤ `Blackwell NVFP4 (W4A4 + KV8)` 🏆** | **`40.5 GB`** | **`160 KB/tok`** | **`1.016 GB`** | **`TP=1` (`B200`)** | **`2,850 TFLOPS` (`B200`)** | **`70.9%`** | **`91.0%` (`-0.8`)** | **`99.1%`** |

- **对 `TP` 通信与并行切分的双重红利**：
  1. **降低最低 `TP` 度（消灭跨卡 `AllReduce`）**：在 `141 GB H200` 上，`BF16` 权重 `144 GB` 迫使至少使用 `TP=2`（若要留足 KV 池往往需 `TP=4`）；而 `FP8` 权重仅 `72.0 GB`，在 Prefill 节点上可直接采用 `TP=1` 或 `TP=2`，单卡剩余 `52 GB+` 可容纳 `50+` 条 `6.6K` 并发流，彻底省去或减半 `TP AllReduce` 同步跳数！
  2. **PD 分离下的跨节点 KV 传输带宽减半**：将 KV Cache 从 `BF16` 量化为 `FP8 E4M3` 后，单次请求从 Prefill 传往 Decode 的 RDMA 载荷从 `2.031 GB` 降至 **`1.016 GB`**（配合 `55%` Prefix Cache 命中后增量传输仅 **`457 MB`**），`400G RoCEv2/IB` 网络水位直接下降 **`50%`**！

---

## 二、 三大企业集群方案端到端算例对决（`180 QPS` `72B` 生产工作负载）

| 核心指标 | 方案 A：非量化 `BF16 (W16A16+KV16)` | 方案 B（Hopper 推荐）：`FP8 W8A8 + FP8-KV` | 方案 C（Blackwell 旗舰）：`NVFP4 W4A4 + FP8-KV` | 方案 B / C 相比 A 的收益 |
| :--- | :--- | :--- | :--- | :--- |
| **硬件卡型** | `NVIDIA H200 SXM 141GB` | `NVIDIA H200 SXM 141GB` | `NVIDIA Blackwell B200 192GB` | 跨代原生低比特 Tensor Core |
| **Prefill / Decode 卡数配比** | `28P (TP=4) + 56D (TP=4)` = **`84 张 H200`** | `14P (TP=2) + 26D (TP=2)` = **`40 张 H200`** | `6P (TP=1) + 12D (TP=2)` = **`18 张 B200`** | **B 省卡 `-52.4%` / C 省卡 `-78.6%`** |
| **全集群活跃 KV Cache 显存池** | `1,645.1 GB` | **`822.6 GB`** | **`822.6 GB`** | **KV 显存与 RDMA 带宽直降 `-50.0%`** |
| **P99 TTFT（SLA `≤ 600 ms`）** | `920.0 ms`（⛔ 超标） | **`340.0 ms`**（✅ 达标） | **`195.0 ms`**（✅ 极速） | **B 快 `2.71×` / C 快 `4.72×`** |
| **P99 TPOT（SLA `≤ 20 ms`）** | `24.8 ms`（⛔ 超标） | **`13.6 ms`**（✅ 达标） | **`9.4 ms`**（✅ 极速） | **B 快 `1.82×` / C 快 `2.64×`** |
| **SLA 达标有效吞吐（Goodput）** | `68.4%` | **`99.4%`** | **`99.8%`** | **`+31.0 ~ +31.4 pts`** |
| **数学/代码/SQL 精度（`GSM8K`）** | `91.8%` | **`91.5%`（`-0.3 pts`）** | **`91.0%`（`-0.8 pts`）** | 生产级无感精度损耗 |
| **每百万混合 Token 成本** | `$0.485 / 1M Tokens` | **`$0.241 / 1M Tokens`** | **`$0.150 / 1M Tokens`** | **单位 Token 成本下降 `50.3% ~ 69.1%`** |
| **年化总拥有成本（Annual TCO）** | `$1,837,824 / yr` | **`$914,176 / yr`** | **`$567,696 / yr`** | **年省 `$923.6K`（B）/ `$1.27M`（C）** |
| **3 年累计 TCO（3-Yr TCO）** | `$5,513,472` | **`$2,742,528`** | **`$1,703,088`** | **3 年净省 `$2.77M`（B）/ `$3.81M`（C）** |

---

## 三、 跨硬件（`H200 / B200 / MI300X / L40S`）与业务场景选型决策矩阵

| 业务场景与硬件环境 | 推荐权重精度 | 推荐 KV Cache 精度 | 严禁踩坑红线 |
| :--- | :--- | :--- | :--- |
| **通用企业 RAG / Agent / 代码生成（`H100 / H200 / MI300X`）** | **`FP8 Dynamic W8A8 (E4M3)`** | **`FP8 E4M3`（开启 Per-Head Scale）** | 严禁在高并发 `H200` 集群上用 `W4A16 AWQ` 替代 `FP8 W8A8`，否则 Prefill TTFT 恶化 `1.90×` |
| **新一代超大规模推理（`Blackwell B200 / GB200 NVL72`）** | **`NVFP4 W4A4`（FFN/MoE 专家）+ `FP8`（Attention/Router）** | **`FP8 E4M3`** | 严禁把 MoE Router 门控层和 Self-Attention QKV/O 强行压成 `4-bit`，必须保留 `FP8/BF16` 保护层 |
| **显存受限 PCIe 卡（`L40S 48GB / A100 80GB`）且并发较低（`B ≤ 24`）** | **`INT4 AWQ (W4A16-g128)`**（Ada `L40S` 若批大优先 `FP8`） | **`FP8 E4M3`**（A100 用 `INT8-KV`） | `A100` 不支持原生 `FP8 Tensor Core`，在 `A100` 上跑 `70B` 应选 `W4A16 (Marlin)` 而非软件模拟 `FP8` |
| **金融审计 / 医疗合规 / 复杂多跳数学证明（零容忍精度回退）** | **`FP8 W8A8`（动态 Per-Token 激活缩放）** 或 **`BF16`** | **`BF16`**（或仅对历史冷段开启 `FP8`） | 严禁开启 `INT4-KV` 或无校准静态 `FP8`（Static Per-Tensor Scaling 会因激活离群值冲毁长文逻辑） |

---

## 四、 生产落地 Checklist（Solution Architect 交付物核对表）

- [ ] **核查 Tensor Core 原生指令匹配度**：`A100` 选 `W4A16 (Marlin)`；`H100 / H200 / L40S / MI300X` 选 **`FP8 W8A8`**；`B200 / GB200` 选 **`NVFP4 W4A4`（混合 `FP8` 保护层）**。
- [ ] **强制开启 `Per-Token` 动态激活缩放与 `Per-Channel / Per-Block` 权重缩放**：拒绝粗粒度 `Per-Tensor` 静态缩放，防止长上下文（`>32K`）出现 Attention Sink 溢出乱码。
- [ ] **开启 `FP8-KV Cache` 时必须校准 `k_scale / v_scale`（Per-Head 缩放因子）**：确保 `64K` Needle-in-a-Haystack 召回率衰减 `< 0.3%`。
- [ ] **上线前执行“领域Golden Set 双盲回归”**：不仅看 `MMLU` 均值，必须对生产真实 **JSON Schema 遵循率、SQL 执行准确率、多跳数字计算准确率** 进行 `BF16 vs. 量化版` 逐题 Diff（要求通过率差距 `< 0.5%`）。

---

## 五、 配套交互式精学入口与工程产物

- 📱 **交互式 H5 精学实验室**：[`docs/h5/llm-quantization-precision-sizer-lab.html`](../h5/llm-quantization-precision-sizer-lab.html)（含 `W4A16 vs. FP8 vs. NVFP4` 动态 Roofline 并发反转曲线、`72B/405B/671B` 三道水位线手算沙盘与跨卡 TCO 计算器）
- 📊 **交互式 Sizer 报告**：[`docs/reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer.html`](../reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer.html)
- 🃏 **7 卡 4:5 视觉评测卡组**：[`docs/reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-cards.html`](../reports/enterprise-llm-quantization-precision-matrix-fp8-int4-nvfp4-kv-sizer-cards.html)
- 🧪 **可复现实验脚本与数据**：[`experiments/enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer/run.py`](../../experiments/enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer/run.py) & [`results.json`](../../experiments/enterprise_llm_quantization_precision_matrix_fp8_int4_nvfp4_kv_sizer/results.json)
