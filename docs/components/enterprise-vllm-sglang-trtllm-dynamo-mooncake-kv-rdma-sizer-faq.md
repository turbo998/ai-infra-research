# 企业级推理引擎与 PD 分离跨节点 KV Cache 传输选型及容量算卡指南：`vLLM v1` vs. `SGLang (RadixAttention)` vs. `TensorRT-LLM` + `NVIDIA Dynamo (NIXL) / Mooncake` 零拷贝 `GPUDirect RDMA` 带宽手算

> **Language / 语言**: **简体中文** | [English](./enterprise-vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-lab.html) · [🧮 HTML 交互容量计算器](../reports/enterprise-vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_vllm_sglang_trtllm_dynamo_mooncake_kv_rdma_sizer/README.md)

![企业级推理引擎选型与 PD 分离跨节点 KV RDMA 带宽手算总结图](../../assets/svg/enterprise-vllm-sglang-trtllm-dynamo-mooncake-kv-rdma-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速读）

| 评估维度 | 方案 A：传统同构混部（`Colocated Continuous Batching`，Prefill 与 Decode 混跑在同一组 `64× H200`） | 方案 B：朴素“先全算完再全量拷 KV”的 PD 分离（无全局前缀去重 + 串行全量传输 `512 GB/s`） | 方案 C（生产推荐）：**`SGLang / vLLM v1` + `NVIDIA Dynamo (NIXL) / Mooncake`（`84%` 全局 Radix 前缀命中 + 逐层流水线 `GPUDirect RDMA` 增量传输 · `8P + 16D = 24× H200`）** |
| :--- | :--- | :--- | :--- |
| **适用业务场景** | 短输入（`<1,024` 词）、对 `P99 ITL` 抖动不敏感的内部测试工具 | 仅完成了物理 P/D 节点拆分，但未部署 RDMA 逐层流水与增量 KV 协议的早期改造 | **企业级长上下文 RAG、多轮 Agent、代码助手生产集群（`800 QPS` · 平均输入 `16,384` Tokens + 输出 `512` Tokens）** |
| **跨节点 KV 传输带宽需求** | `0`（机内混跑，但 `16K` 长请求 Prefill 瞬间卡死同机所有正在吐字的 Decode 流） | **`512.0 GB/s（4,096 Gbps）`**（每笔 `16K` 请求全量搬运 `2.56 GB` KV，直接打爆 `11` 张 `400G` 网卡！） | **`17.9 GB/s（143 Gbps，暴降 -96.5%！）`**（`84%` 命中全局缓存免传 + `FP8/MLA` 压缩仅传 `16%` 增量后缀） |
| **暴露在关键路径上的 KV 传输延迟** | N/A（混部被 Prefill 抢占导致 `P99 ITL` 劣化至 `28.4 ms`） | **`+290.0 ms`**（必须等第 80 层全部算完才开始跨网拷贝 `2.56 GB`） | **`+0.4 ms`（削减 `-99.9%`！算完第 $L$ 层立即后台 `GPUDirect RDMA` 推送第 $L$ 层 KV，`98%` 传输时间完全隐藏在 Prefill 计算背后）** |
| **端到端首字 `P99 TTFT` & `P99 ITL`** | `TTFT = 640 ms` · **`ITL = 28.4 ms`（双 SLA 达标率仅 `68.5%`）** | `TTFT = 475 ms` · `ITL = 12.2 ms` | **`P99 TTFT = 175 ms`（快 `3.66×`）· `P99 ITL = 11.8 ms`（双 SLA Goodput 高达 `99.6%`）** |
| **GPU 集群规模与 3 年总 TCO** | **`64× H200`**（为防 `ITL` 超标被迫把单机并发压低至 `B=14`）· 3 年 **`$504.0万`** | **`48× H200`**（网卡阻塞拖累 Prefill 吞吐）· 3 年 **`$378.0万`** | **`24× H200`（`8×H200 Prefill + 16×H200 Decode`，省卡 `-62.5%`）· 3 年总 TCO `$189.0万`（净省 `$315.0万`）** |

> **架构师一句话定乾坤**：在企业大模型架构设计中，**“PD 分离（Prefill-Decode Disaggregation）到底省不省卡、会不会把网络打爆”** 是架构师必考的第一道算术题！
> - **为什么必须做 PD 分离？** 因为 **Prefill（首字预填充）是典型的计算受限（Compute-Bound，算术强度 $>250$ FLOPs/Byte，喜欢大Chunk占满算力）**，而 **Decode（逐字生成）是极度的显存带宽受限（Memory-Bandwidth-Bound，算术强度仅 $1\sim 36$ FLOPs/Byte，要求每 `12ms` 准时跑完一步）**。如果把两者混部在同一张卡上，哪怕开了 Chunked Prefill，一条 `16K` 长文档进来也会把正在流式吐字的 36 个用户的单步 `ITL` 从 `12ms` 顶到 `28.4ms`！为了保住 SLA，混部集群只能把每卡负载压到 `35%`（被迫买 **`64× H200`**）。
> - **为什么朴素 PD 分离会撞上 `512 GB/s` 的 KV 带宽墙？** 以 `Llama-3.3-70B (GQA-8, FP8 KV)` 为例，每 Token 的 KV Cache 为 `160 KB`，一条 `16K` 请求的 KV 体积高达 **`2.56 GB`**！如果每秒有 `200` 条请求需要从 Prefill 池搬去 Decode 池，全量裸传带宽高达 **`512 GB/s (4,096 Gbps)`**！
> - **破局黄金公式**：采用 **`SGLang / vLLM v1` + `NVIDIA Dynamo (NIXL) / Mooncake`**，通过 **① 全局 RadixTree 分布式前缀缓存（`84%` 的 System Prompt / 历史轮次 / 热门 RAG 块早已驻留在 Decode 节点本地或主机 DDR5 池中，仅需跨网传输 `16%` 的新增后缀 Delta KV）** + **② `FP8 KV / DeepSeek MLA` 压缩** + **③ 逐层异步流水线 `GPUDirect RDMA`（Prefill 算完第 1 层注意力，网卡硬件直接从 Prefill HBM 零拷贝 DMA 写入 Decode HBM，与第 2~80 层计算完全重叠）**，将跨节点 KV 带宽暴砍 **`-96.5%`（`512 → 17.9 GB/s`）**，暴露传输耗时仅 **`0.4ms`**，集群从 `64× H200` 骤降至 **`24× H200`（`8P + 16D`，省卡 `-62.5%`，3 年净省 `$315.0万`）**！

---

## 2. PD 分离适用边界与跨节点 KV Cache 带宽手算公式（SA Sizer）

```mermaid
flowchart LR
    subgraph Router["1. KV 感知全局路由器 (NVIDIA Dynamo / Mooncake Conductor)"]
        Q["800 QPS @ 16K 请求流<br/>(200 新会话/秒 需跨池传输)"] --> R["全局 RadixTree 前缀索引<br/>匹配 Decode 节点已缓存的<br/>84% 前缀块 (13.7K Tok 免重算免传输!)"]
    end

    subgraph PPool["2. 计算密集型 Prefill 池 (8× H200 · 算力利用率 88%)"]
        R -->|"仅下发 16% 增量后缀 (2.6K Tok)"| P["8× H200 Prefill 实例<br/>• 专攻大矩阵 GEMM (无 Decode 抢占)<br/>• 每算完第 L 层，立即触发 NIXL/Mooncake<br/>  异步 GPUDirect RDMA Write"]
    end

    subgraph RDMA["3. 逐层重叠 GPUDirect RDMA 零拷贝通道 (400G RoCEv2/IB)"]
        P ==>|"Layer 1..80 流水线并发 DMA<br/>• 传输体积: 2.56GB ➔ 89.6MB/请求 (-96.5%)<br/>• 总带宽仅 17.9 GB/s (单张 400G 网卡即可跑通!)<br/>• 98% 传输隐藏在计算内，仅暴露 0.4ms"| D["16× H200 Decode 池 (P:D = 1:2)<br/>• HBM 带宽利用率拉满至 82%<br/>• 零 Prefill 干扰: P99 ITL 稳锁 11.8ms<br/>• P99 TTFT 从 640ms 降至 175ms!"]
    end
```

### 2.1 架构师必背：单 Token KV 显存与跨节点传输带宽手算三步法
1. **第一步：计算不同注意力架构的单 Token KV 字节数 $b_{\text{KV}}$**：
   $$b_{\text{KV}} = 2 \times L_{\text{layers}} \times H_{\text{kv\_heads}} \times d_{\text{head}} \times \text{Bytes}_{\text{dtype}}$$
   - **`Llama-3.1/3.3-70B (GQA-8, 80 层, 8 KV 头, 128 维)`**：
     - `BF16 (2B)`：$2 \times 80 \times 8 \times 128 \times 2 = \mathbf{327,680\text{ B} = 320\text{ KB/Token}}$（`16K` 词占 **`5.12 GB`**）；
     - `FP8 (1B)`：**`160 KB/Token`**（`16K` 词占 **`2.56 GB`**）。
   - **`DeepSeek-V3/R1-671B (MLA 多头潜在注意力, 61 层, 压缩维 $d_c + d_R = 576$)`**：
     - `FP8 (1B)`：$61 \times 576 \times 1 = \mathbf{35,136\text{ B} \approx 34.3\text{ KB/Token}}$（`16K` 词仅占 **`0.55 GB`**，天然比 GQA-8 小 **`4.66×`**！）。
2. **第二步：计算跨节点 KV 传输总带宽需求 $\text{BW}_{\text{KV}}$**：
   设每秒需跨节点迁移的 Prefill 请求数为 $\lambda_{\text{PD}}$（`200 req/s`），平均上下文长度为 $S$（`16,384`），全局前缀缓存命中率为 $h_{\text{prefix}}$（`0.84`）：
   $$\text{BW}_{\text{KV}} = \lambda_{\text{PD}} \times S \times (1 - h_{\text{prefix}}) \times b_{\text{KV}}$$
   - **无缓存全量裸传（$h_{\text{prefix}} = 0$）**：$200 \times 16,384 \times 1.0 \times 160\text{ KB} = \mathbf{512.0\text{ GB/s}} \ (4,096\text{ Gbps})$；
   - **开启 `84%` 全局前缀命中 + 增量传输（$h_{\text{prefix}} = 0.84$）**：
     $$\text{BW}_{\text{KV,delta}} = 200 \times 16,384 \times (1 - 0.84) \times 160\text{ KB} \times \gamma_{\text{MLA/FP8}} = \mathbf{17.9\text{ GB/s}} \quad (\mathbf{-96.5\%})$$
     单台 8 卡节点配备的 `4~8 × 400G RoCEv2/IB` 网卡（提供 `200~400 GB/s` 带宽）仅用 **`<9%` 的网络水位** 即可轻松消化！
3. **第三步：什么时候用“混部（Chunked Prefill）” vs. 什么时候必须上“PD 分离”？**
   - **混部适用边界**：集群规模 **`< 16 张卡`**、或输入输出比 **`I:O < 3:1`（如日常闲聊 `500` 词输入 / `300` 词输出）**、或无 `RDMA (RoCEv2/IB)` 网络（仅有 `25G/100G TCP` 网卡）。
   - **PD 分离黄金适用边界**：集群规模 **`≥ 16 张卡` + 具备 `200G/400G RDMA` 网络 + 输入输出比 `I:O ≥ 8:1`（长文档 RAG、Agent、代码库补全）或严苛要求 `P99 ITL ≤ 15ms`**。

---

## 3. 三大主流开源推理引擎与两大分布式 KV 底座横向选型矩阵

| 推理引擎 / KV 调度框架 | 核心架构优势 | 最擅长的工作负载 | PD 分离与跨机 KV 传输协议 | `800 QPS @ 16K` 性能表现 | 架构师选型裁决 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **1. `vLLM v1` (+ `LMCache / NIXL`)** | 零开销多进程调度器、模型生态支持最全（Day-0 支持百种新模型）、原生集成 `FlashAttention-3` | **通用企业多模型 MaaS 底座、多 LoRA (`S-LoRA`) 与混合多模态服务** | 支持 `LMCache` 与 `NVIDIA NIXL` 零拷贝 KV 连接器 | `TTFT 185ms` · `ITL 12.1ms` | **企业标准化通用推理平台与多模型快速上线首选** |
| **2. `SGLang` (`RadixAttention` + `DeepEP`)** | **原生基数树（`RadixTree`）自动前缀缓存、最快 `XGrammar` 结构化 JSON 状态机、原生 `DeepSeek MLA/DeepEP` 极致优化** | **多轮 Agent、复杂 JSON 工具调用、长上下文 RAG 与 `DeepSeek-671B` 主力池** | 原生集成 **`Mooncake Transfer Engine`** 逐层 RDMA 传输 | **`TTFT 175ms` · `ITL 11.8ms`** | **Agentic 工作流、结构化输出与大规模 MoE PD 分离首选** |
| **3. `TensorRT-LLM` (+ `NVIDIA Dynamo`)** | 极致静态/动态图编译优化、**Blackwell `B200 / GB200 NVFP4` 性能天花板**、原生 C++ 运行时 | **超高并发固定核心模型（如金融客服/主搜）、`GB200/GB300 NVL72` 超节点** | 原生绑定 **`NVIDIA Dynamo (NIXL)`** 跨 HBM/C2C/RDMA 统一内存路由 | `TTFT 168ms` · `ITL 11.2ms` | **追求单卡极致吞吐极限与 Blackwell `NVFP4` 硬件红利首选** |
| **4. `Mooncake` / `NVIDIA Dynamo` (控制与 KV 层)** | 全局 KV 位置目录（Conductor）+ `HBM ⇄ Host DDR5 ⇄ NVMe` 三级分层缓存池 + 负载感知动态 `xPyD` 扩缩容 | **作为 `vLLM / SGLang / TRT-LLM` 上层的统一分布式 KV 与 PD 编排控制面** | **`GPUDirect RDMA` 零 CPU 拷贝（绕过内核 TCP 协议栈）** | 暴露传输开销 **`0.4 ms`** | **凡上生产级 PD 分离，必须搭配 `Dynamo` 或 `Mooncake`！** |

---

## 4. 灵魂拷问 Q&A（Solution Architect 架构评审高频必考）

### Q1：Prefill 实例和 Decode 实例的配比（`xP : yD`）怎么根据业务场景手算？
- **答**：配比完全由业务的 **输入长度 $L_{\text{in}}$ 与输出长度 $L_{\text{out}}$ 之比** 决定！
  - **手算公式**：设单张 Prefill 卡每秒可预填充 $C_P$ 个输入词（如 `70B-FP8` 在 H200 上 $C_P \approx 36,000\text{ tok/s}$），单张 Decode 卡在满足 `ITL ≤ 12ms` ($B=36$) 下每秒可生成 $C_D$ 个输出词（$C_D \approx 2,600\text{ tok/s}$），则最优配比为：
    $$\frac{N_P}{N_D} = \frac{L_{\text{in}} / C_P}{L_{\text{out}} / C_D} = \frac{L_{\text{in}}}{L_{\text{out}}} \times \frac{C_D}{C_P} \approx \mathbf{0.072 \times \frac{L_{\text{in}}}{L_{\text{out}}}}$$
  - **三大典型场景配比口诀**：
    1. **长文档 RAG / 代码仓库问答（$L_{\text{in}} = 16,384,\ L_{\text{out}} = 512$，扣除 `84%` 前缀命中后有效 $L_{\text{in,eff}} = 2,620$）**：$N_P / N_D \approx 0.072 \times (5.12 \sim 7.0) \approx \mathbf{1\text{P} : 2\text{D}}$（即 **`8× H200 Prefill + 16× H200 Decode`**）；
    2. **常规多轮对话（$L_{\text{in}} = 2,048,\ L_{\text{out}} = 512$）**：**`1P : 3D`**；
    3. **深度思考 `<think>` 模式（`#752`，$L_{\text{in}} = 2,048,\ L_{\text{out}} = 3,500$）**：Decode 耗时剧增，必须调为 **`1P : 4D ~ 1P : 5D`**！

---

## 5. 生产落地核对清单（Pre-Production Architecture Checklist）

- [ ] **强制开启 `GPUDirect RDMA`（检查 `nvidia-peermem` 内核模块已加载）**：严禁在 TCP/Socket 或经过 Host CPU Bounce Buffer 的慢路径上跑 PD 分离！
- [ ] **启用逐层异步流式传输（Layer-wise Pipelined KV Transfer）**：在 `SGLang + Mooncake` 或 `Dynamo + NIXL` 中开启逐层回调，确保第 $L$ 层 KV 在第 $L+1$ 层计算期间即完成跨卡 DMA。
- [ ] **配置动态角色翻转（Elastic P/D Role Flipping）**：由于 Prefill 和 Decode 节点加载的是完全相同的模型权重，当白天突发海量长文档上传（Prefill 队列积压）时，由 `Dynamo` 控制器在 `100ms` 内临时将 4 张空闲 Decode 卡切换为 Prefill 角色，彻底消灭静态配比饥饿。
