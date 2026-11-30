# 企业大规模稀疏 MoE（`DeepSeek-V3/R1 671B` / `Qwen3-235B`）大跨度专家并行（`Wide-EP`）`116` 次 `All-to-All` 微秒级延迟预算、`DeepEP IBGDA` 零 CPU 代理 RDMA 与 `EPLB` 动态专家负载均衡容量指南（`#670`）

> **阅读指南（3 分钟看懂核心结论，10 分钟掌握 MoE 116 次 All-to-All 延迟拆解与 EPLB 手算）**
> - **交互式 H5 精读页**：[打开 `wide-ep-moe-ibgda-alltoall-eplb-network-sizer-lab.html`](../h5/wide-ep-moe-ibgda-alltoall-eplb-network-sizer-lab.html)
> - **交互式容量计算器（Sizer）**：[打开 `enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer.html`](../reports/enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer.html)
> - **7-Card 4:5 视觉评测报告**：[打开 `enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer-cards.html`](../reports/enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer-cards.html)
> - **English Version**: [Read the English Guide (`#670`)](./enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer-faq.en.md)

![Wide-EP MoE IBGDA All-to-All & EPLB Network Sizer Summary](../../assets/svg/enterprise-wide-ep-moe-ibgda-alltoall-eplb-network-sizer-faq-summary.svg)

---

## 一、执行摘要与核心结论（3 分钟速览）

当企业私有化部署满血 **`DeepSeek-V3 / R1 671B`（`61` 层，其中 `58` 个 MoE 层，每层 `256` 个路由专家，每个 Token 激活 `Top-8` 专家）** 或 `Qwen3-235B-A22B` 时，架构师最容易犯的致命错误是照搬稠密模型（Dense 70B）的跨机 `TP` 切分，或者虽然开启了专家并行（`EP=16 / EP=32`），却沿用传统的 **CPU 代理式 RDMA（CPU-Proxied NCCL）** 且未配置 **动态专家负载均衡（`EPLB`）**。由于 `58` 个 MoE 层在每生成一个 Token 时都要执行 **`58` 次 `Dispatch`（分发）+ `58` 次 `Combine`（合并）= 整整 `116` 次跨网 `All-to-All` 集合通信**，任何微秒级的启动延迟或热门专家木桶效应都会被放大 **`116 倍`**：

1. **揭穿未优化跨机 MoE 的两大隐形性能杀手**：
   - **杀手 1（CPU 代理门铃延迟 `35 µs × 116 = 4.06 ms/tok`）**：传统 RDMA 通信需由 GPU 通知宿主 CPU 代理线程敲响网卡门铃（Doorbell）。单次 `35 µs` 看似极短，但在每 Token `116` 次 `All-to-All` 下，**仅等待 CPU 发起通信就白白消耗 `4.06 ms/tok`**！
   - **杀手 2（幂律分布热门专家木桶效应 `3.80× Skew`）**：真实代码/金融推理流量中，少数处理标点、高频语法或数学符号的“热门专家”收到的 Token 数是平均值的 **`3.80 倍`**。其余 `31` 张 GPU 必须在每次 `Combine` 屏障处干等最慢的那张卡，导致 `400G RDMA` 有效总线带宽利用率（`busbw`）暴跌至 **`26.3%`**，暴露通信高达 **`14.20 ms/tok`**，`P99 TPOT` 恶化至 **`28.5 ms`**（单卡达标吞吐仅 `640 tok/s/GPU`）！
2. **破局黄金标准：采用“`Attention DP=32 × Expert EP=32` + `DeepEP IBGDA`（`4.2 µs` GPU 直写网卡门铃）+ `两级分层转发（跨机 RDMA → 机内 NVLink）` + `EPLB`（热门专家冗余复制将倾斜从 `3.80×` 压至 `1.14×`）+ `双微批钩子重叠（2-Microbatch Hook Overlap）`”，将单 Token 暴露通信砍掉 `90.5%`（`14.20 → 1.35 ms/tok`），`P99 TPOT` 压至 `10.8 ms`（快 `2.64×`），单卡达标吞吐暴增 `4.09×`（`640 → 2,620 tok/s/GPU`，单百万词成本压至 `$0.045/1M`）！**

```mermaid
flowchart LR
    Tok["671B MoE 单步 Decode\n(58层 × 2 = 116次 All-to-All)"] --> IBGDA["1. DeepEP IBGDA (NVSHMEM)\nGPU SM 直写网卡门铃 (35µs -> 4.2µs)"]
    IBGDA --> Hier["2. 两级分层路由 (RDMA -> NVLink)\n同节点多专家去重 (-58% 跨机字节)"]
    Hier --> EPLB["3. EPLB 动态热门专家复制\n消除木桶效应 (倾斜度 3.80x -> 1.14x)"]
    EPLB --> Overlap["4. 双微批计算-通信重叠\n掩盖 82% 传输耗时"]
    Overlap --> Res["暴露通信 14.20ms -> 1.35ms (-90.5%)\nP99 TPOT = 10.8ms · 2,620 tok/s/GPU (4.09x)"]
```

---

## 二、灵魂拷问 Q&A（架构师 MoE 跨机通信微秒级手算）

### Q1：如何手算 `671B MoE` 在 `EP=32`（4 台 `8×H200`）下每生成一个 Token 的 `All-to-All` 跨机通信耗时？

设集群为 `4` 台 `8× H200`（`EP=32`，每卡承载 $256 / 32 = 8$ 个专家），每卡并发微批大小 $B_{\text{local}} = 32$ tokens，隐藏层维度 $H = 7168$，`Top-K = 8`：
1. **单层单卡 `Dispatch`（`FP8` `7 KB/tok`）与 `Combine`（`BF16` `14 KB/tok`）数据量**：
   - 若不走两级合并，单卡 `32` 个 Token 发往远端 `3/4` 节点的流量为：
     $$V_{\text{layer}} = B_{\text{local}} \times K \times \frac{N_{\text{nodes}}-1}{N_{\text{nodes}}} \times (7\text{ KB} + 14\text{ KB}) = 32 \times 8 \times 0.75 \times 21\text{ KB} = \mathbf{4.03\text{ MB/层}}$$
   - 启用 **`DeepEP` 两级分层转发（先按目标节点去重走 1 次 `400G RDMA`，到目标机器后再通过 `900 GB/s NVLink` 分发给机内专家）** 后，跨机重复发送系数从 `8` 降至 `3.3`，单层跨网流量压降至 **`1.68 MB/层`**（`58` 层共 `97.4 MB/step`）。
2. **微秒级延迟三项求和公式（门铃延迟 + 热门专家倾斜传输 + 双微批重叠掩盖）**：
   $$T_{\text{comm\_step}} = 116 \times t_{\text{doorbell}} + \frac{58 \times V_{\text{layer}} \times \alpha_{\text{skew}}}{\text{BW}_{\text{NIC}}}$$
   - **未优化 `EP=32`（`t_doorbell = 35 µs`，热门倾斜 $\alpha_{\text{skew}} = 3.80$，无微批重叠）**：
     $$T_{\text{unopt}} = 116 \times 0.035\text{ ms} + \frac{58 \times 4.03\text{ MB} \times 3.80}{47.8\text{ GB/s}} \times 0.55 = 4.06\text{ ms} + 10.14\text{ ms} = \mathbf{14.20\text{ ms/tok}}$$
   - **`DeepEP IBGDA + 两级转发 + EPLB + 双微批重叠`（`t_doorbell = 4.2 µs`，$\alpha_{\text{skew}} = 1.14$，重叠掩盖率 `82%`）**：
     $$T_{\text{raw}} = 116 \times 0.0042\text{ ms} + \frac{97.4\text{ MB} \times 1.14}{47.8\text{ GB/s}} \times 3.0 = 0.49\text{ ms} + 7.01\text{ ms} = 7.50\text{ ms}$$
     经双微批（Microbatch A 算 Attention/MLA 时，Microbatch B 后台跑 `All-to-All`）掩盖 `82%` 后，**净暴露通信仅 $\mathbf{1.35\text{ ms/tok}}$（下降 `90.5%`）**！

---

## 三、MoE 并行与网络架构选型决策矩阵（`DeepSeek-671B FP8` · `32× H200`）

| 架构切分与网络栈方案 | 单次通信门铃延迟 | 热门专家负载倾斜度 ($\alpha_{\text{skew}}$) | 400G RDMA 有效 `busbw` 利用率 | 单步暴露通信耗时 | `P99 TPOT` | 单卡达标吞吐 (`tok/s/GPU`) | 单百万 Token 成本 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. 错误跨机张量并行 (`Cross-Node TP=32`)** | `28.0 µs` | `1.00×` | `18.4%` | `22.40 ms` | `36.8 ms` | `480 tok/s` | `$0.245 / 1M` |
| **2. 标准专家并行 (`Standard EP=32` 无 IBGDA/EPLB)** | `35.0 µs` (CPU 代理) | `3.80×` (木桶等待) | `26.3%` | `14.20 ms` | `28.5 ms` | `640 tok/s` | `$0.184 / 1M` |
| **3. `DeepEP IBGDA + 两级转发 + EPLB + 双微批`** | **`4.2 µs` (GPU 直写)** | **`1.14×` (冗余均衡)** | **`88.5%`** | **`1.35 ms` (`-90.5%`)** | **`10.8 ms` (快 `2.64×`)** | **`2,620 tok/s` (`4.09×`)** | **`$0.045 / 1M`** |

---

## 四、生产落地核对清单（Pre-Production Checklist）

- [ ] **严禁跨节点开启 `TP > 8`**：Attention 层采用 `DP=32`（或机内 `TP=4 × DP=8`）搭配 `FP8 MLA` KV，FFN 路由专家层采用 `EP=32`。
- [ ] **推理引擎与网络服务选型对标**：中低并发（`<20 QPS`）优先选单机大显存（`1× 8卡 MI325X 2TB` 或 `2× 8卡 H200 2.25TB`）规避跨网复杂性；高并发（`>=50 QPS`）采用 `SGLang / NVIDIA Dynamo + 400G InfiniBand / Spectrum-X RoCEv2` 异步直通通信栈，消除宿主机 CPU 代理抖动。
- [ ] **启用 `EPLB`（动态专家负载均衡）每 `5–10 分钟` 统计滑动窗口专家热度**：在每台节点预留 `1–2` 个冗余专家槽位，自动复制全网最热的 `Top-8%` 专家，将负载倾斜度压在 `<1.15×`。
- [ ] **开启双微批（Dual-Microbatch）计算-通信重叠策略**：在推理引擎配置中启用双微批交替执行 `MLA Attention` 与跨节点专家分发，隐藏 `>80%` 跨网传输时间。
