# 企业级机密计算与主权大模型（`Confidential AI / GPU TEE`）选型及性能损耗算卡指南：`Hopper H200 CC-On / PPCIE` vs. `Blackwell 原生线速 TEE-I/O` + `Intel TDX / AMD SEV-SNP`（#808）

> **Language / 语言**: **简体中文** | [English](./enterprise-confidential-ai-gpu-tee-h200-blackwell-tdx-attestation-sizer-faq.en.md) · [📱 打开交互式 H5 精读与机密计算 GPU TEE 算卡沙盘](../h5/confidential-ai-gpu-tee-h200-blackwell-tdx-attestation-lab.html) · [🧮 打开独立交互计算器 (Sizer)](../reports/enterprise-confidential-ai-gpu-tee-h200-blackwell-tdx-attestation-sizer.html) · [🃏 查看 7-Card 4:5 评测报告](../reports/enterprise-confidential-ai-gpu-tee-h200-blackwell-tdx-attestation-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_confidential_ai_gpu_tee_h200_blackwell_tdx_attestation_sizer/README.md) · [返回总目录](../full-catalog-zh.md)

![企业级机密计算与主权大模型 GPU TEE Hopper PPCIE vs Blackwell 原生 TEE-I/O 性能损耗与算卡总览](../../assets/svg/enterprise-confidential-ai-gpu-tee-h200-blackwell-tdx-attestation-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速览）

| 评估维度 | 方案 A：明文云原生集群 (`Plaintext GPU` · 仅传输 TLS 与落盘加密，内存/显存对宿主机管理员明文可见) | 方案 B：Hopper `H200 CC-On` 默认软件弹跳缓冲 (`Unoptimized Bounce Buffers` · 每次 PCIe 传输经 CPU 加密拷贝) | 方案 C：Hopper `H200 PPCIE` 调优模式 (`Protected PCIe/NVLink` + 预注册常驻加密环池) ✅ | 方案 D：**Blackwell `B200 / GB200` 原生硬件线速 `TEE-I/O` (`PCIe Gen6 + NVLink 5` 硅片内联加解密)** 🚀 |
|---|---|---|---|---|
| **目标主权/金融合规场景（可调）** | 无法满足金融核心交易、医疗基因、主权政务云“云厂商宿主机 Root / Hypervisor 零信任（Data-in-Use 内存态加密）”红线 | **`600 QPS` 主权/金融私有化推理**（`Intel TDX / AMD SEV-SNP` 机密虚拟机 `CVM` + `GPU TEE` 联合远程证明） | 同左（在 8 卡 H200 节点上开启多卡 `PPCIE` 受保护 NVLink 域与预分配 Bounce Buffer 环） | 同左（利用 Blackwell 芯片内置的硬件线速 `AES-GCM-256` 引擎实现零拷贝机密计算） |
| **主机至 GPU (`PCIe H2D/D2H`) 有效带宽** | `54.0 GB/s`（100% 线速基线） | **`17.2 GB/s` ❌（暴跌 `-68.1%`！卡在 `SWIOTLB` 弹跳缓冲区拷贝与 CPU 单核 `AES-GCM` 软加密）** | **`44.8 GB/s` ✅（恢复至 `83.0%` 线速，消除动态页分配开销）** | **`108.5 GB/s` ✅（PCIe Gen6 硬件内联线速加解密，损耗 `< 2.2%`！）** |
| **多卡集合通信 (`NVLink AllReduce`) 损耗** | `0.0%`（明文 NVLink） | **`-28.5%` ❌**（跨卡张量经 PCIe 绕行 CPU 弹跳重加密） | **`-6.4%` ✅**（启用 `PPCIE` 硬件 NVLink 链路层计数加密） | **`-1.8%` ✅**（第五代 `1.8 TB/s` NVLink 原生硬件线速内联加密） |
| **端到端延迟 (`P99 TTFT` / `P99 ITL`) 与加密税** | `160 ms` / `10.2 ms`（`0%` 加密税，但**合规一票否决** ❌） | `285 ms` ❌ / `15.4 ms` ❌（**`+50.0%` 机密计算硬件税**） | **`174 ms` ✅ / `11.0 ms` ✅（机密计算延迟税压降至 `+8.6%`！）** | **`164 ms` ✅ / `5.8 ms` ✅（机密计算延迟税仅 `+2.4%`，几乎零感知！）** |
| **承载 `600 QPS` 所需卡数与 3 年总 TCO** | `64× H200`（`$504.0万` · 不合规） | **`96× H200`（`$756.0万` · 为抵消 `-33%` 吞吐衰减被迫多买 `32` 张卡！）** | **`72× H200`（`$567.0万` · 比未调优 `CC-On` 少买 `24` 张卡，净省 `$189.0万`）** | **`24× B200`（`$273.6万` · 比未调优 Hopper TEE 净省 `$482.4万 / -63.8%`！）** |

---

## 2. 灵魂拷问 Q&A：为什么在 Hopper H100/H200 上直接打开 `CC-On`（机密计算）会让大模型吞吐暴跌 33%，而 `PPCIE` 调优与 Blackwell `TEE-I/O` 能把机密计算税压到 3% 以内？（Real-World Pain Points）

### Q1：什么是“使用中数据加密（Data-in-Use Protection / GPU TEE）”，为什么金融、医疗与跨国主权客户连云厂商的宿主机 Hypervisor 都不信任？
1. **传统云安全的最后一块盲区（内存与显存明文暴露）**：
   - 静态存储有磁盘 `AES-256` 加密（Data-at-Rest），网络传输有 `TLS 1.3`（Data-in-Transit）；但当模型权重与客户的绝密并购合同、核心代码或病历进入服务器跑推理时，**它们在主机 DDR5 内存、PCIe 总线以及 GPU HBM 显存中传统上全是明文**！
   - 拥有宿主机物理 Root 权限的云运维人员、被攻陷的 KVM Hypervisor、或者挂在 PCIe 总线上的硬件探针，只需执行一次 `dd /dev/mem` 或 DMA 抓取，就能直接偷走企业耗资千万训练的私有模型权重或高管对话明文！
2. **`CPU CVM (Intel TDX / AMD SEV-SNP) + NVIDIA GPU TEE` 双重硬件飞地（Enclave）机理**：
   - 主机侧通过 CPU 内存控制器硬件密钥实时加密整个虚拟机内存（Hypervisor 读到的全是乱码）；
   - GPU 侧开启 **`CC-On`（Confidential Computing Mode）**：关闭所有未经签名的调试端口与直接 BAR 映射，由 GPU 内部的硬件安全协处理器（`GSP / SEC2`）与 CPU 机密虚拟机通过 **`SPDM` 协议建立端到端 `AES-GCM-256` 加密会话**，确保跨越 PCIe 总线与 NVLink 的每一个字节都经过加密与完整性校验（MAC）！

### Q2：为什么默认打开 Hopper `CC-On` 会导致 PCIe 带宽暴跌 `-68.1%`，架构师如何通过三项调优把吞吐抢回来？
1. **未调优 Hopper `CC-On` 的性能杀手（CPU 软件弹跳缓冲 `Bounce Buffer`）**：
   - 当 GPU 处于 `CC-On` 模式时，GPU 无法直接读取加密的主机应用内存，必须先由 CPU 把数据拷入一段未加密的共享弹跳缓冲区（`SWIOTLB Bounce Buffer`），由 CPU 执行 **`AES-GCM-256` 软件加密** 后通过 DMA 发给 GPU 的 `SEC2` 解密引擎；
   - 如果每次 Tokenizer 输入、KV Cache 换入或异步日志都在运行时动态申请/释放弹跳页并由单核 CPU 串行软加密，主机到显存（`H2D`）有效带宽会从 `54.0 GB/s` 暴跌至 **`17.2 GB/s`（`-68.1%`）**！更糟的是，如果多张 GPU 之间未开启 **`PPCIE`（Protected PCIe / NVLink）**，跨卡 `AllReduce` 流量会被迫退回主机内存重加密，导致多卡推理延迟飙升 **`+42%`**！
2. **Hopper `PPCIE` 三步抢救法则（将机密计算损耗从 `+50%` 压至 `+8.6%`）**：
   - **法则 ①（开启多卡 `PPCIE` 受保护 NVLink 域）**：将整台 8 卡 H200 的 NVSwitch 与 8 张 GPU 纳入同一个硬件信任域，使机内 `TP=8` 通信直接在 NVLink 物理层做轻量计数器模式加密，彻底绕开 CPU 弹跳缓冲区；
   - **法则 ②（预分配常驻锁页弹跳环池 `Pre-Registered Pinned Bounce Ring` + 多核并行 `AES-NI / VAES`）**：在 `vLLM / SGLang` 启动时一次性预注册 `16 GB` 常驻 DMA 弹跳环，并用多线程 `AVX-512 VAES` 并行喂饱 GPU 的双加密通道，将 PCIe 有效带宽恢复至 **`44.8 GB/s`**；
   - **法则 ③（升级至 Blackwell `B200 / GB200` 原生硬件 `TEE-I/O`）**：Blackwell 直接在 PCIe Gen6 与 NVLink 5 硬件控制器内部集成了 **全线速硬件内联加解密引擎（Inline Crypto Engine）**，彻底消灭 CPU 弹跳拷贝，使机密计算延迟税降至 **`+2.4%`（`164ms` vs 明文 `160ms`）**！

---

## 3. 企业级零信任机密计算大模型（`CVM + GPU TEE + 远程证明 KMS`）参考架构图

```mermaid
flowchart TD
    subgraph Attest["1. 启动期：零信任双端硬件远程证明与模型密钥释放 (Zero-Trust Attestation)"]
        A1["机密虚拟机 CVM (Intel TDX / AMD SEV-SNP) + H200/B200 GPU TEE 启动"]
        A2["NVIDIA Remote Attestation Service (NRAS) + Azure/企业机密计算验证器<br/>校验：CPU TCB 固件哈希 + GPU VBIOS/GSP 签名 + CC/PPCIE 开启状态"]
        A3["企业主权 KMS / HSM 验证通过后，仅向飞地内部内存直接释放模型解密私钥<br/>(云厂商宿主机 Root 与运维人员全程 0 权限接触明文权重!)"]
        A1 --> A2 --> A3
    end

    subgraph DataPlane["2. 运行期：端到端全内存态加密推理通路 (600 QPS)"]
        direction LR
        subgraph CVM["Intel TDX / AMD SEV-SNP 加密主机内存 (AES-XTS 硬件内存加密)"]
            C1["客户端 TLS 1.3 终结在 CVM 飞地内部<br/>预注册 16GB Pinned Bounce Ring (Hopper) 或 TEE-I/O 直通 (Blackwell)"]
        end
        subgraph GPUTEE["NVIDIA H200 (PPCIE) / Blackwell B200 (TEE-I/O) 硬件受保护显存域"]
            G1["PCIe 通道：SPDM 会话密钥 + AES-GCM-256 加密 DMA<br/>机内 NVLink 通道：NVLink 硬件线速链路加密 (TP=8 零回退 CPU!)<br/>Hopper PPCIE 损耗仅 +8.6% · Blackwell TEE-I/O 损耗仅 +2.4%!"]
        end
        CVM <-- "AES-GCM-256 Encrypted PCIe / TEE-I/O" --> GPUTEE
    end

    A3 --> DataPlane

    style Attest fill:#eff6ff,stroke:#2563eb,stroke-width:2px
    style GPUTEE fill:#ecfdf5,stroke:#059669,stroke-width:2px
```

---

## 4. 四种机密计算（`Confidential AI`）架构性能损耗与 3 年 TCO 对比矩阵（`600 QPS`）

| 评估指标 | 方案 A：明文 GPU 集群 (`Plaintext` · 不合规) | 方案 B：Hopper `H200 CC-On`（未调优软件弹跳） | 方案 C：**Hopper `H200 PPCIE`（调优受保护 NVLink + 常驻弹跳池）** ✅ | 方案 D：**Blackwell `B200` 原生硬件线速 `TEE-I/O`** 🚀 |
|---|---|---|---|---|
| **宿主机 Root / Hypervisor 防护** | **无防护（内存/显存明文裸奔 ❌）** | `100%` 硬件加密隔离 | **`100%` 硬件加密隔离 ✅** | **`100%` 硅片级线速硬件隔离 ✅** |
| **PCIe `H2D/D2H` 有效加密带宽** | `54.0 GB/s`（明文） | `17.2 GB/s` ❌（跌 `-68.1%`） | **`44.8 GB/s` ✅（恢复 `83%`）** | **`108.5 GB/s` ✅（Gen6 硬件内联）** |
| **多卡 `NVLink AllReduce` 吞吐损耗** | `0.0%` | `-28.5%` ❌ | **`-6.4%` ✅** | **`-1.8%` ✅** |
| **端到端 `P99 TTFT` / `P99 ITL`** | `160 ms` / `10.2 ms` | `285 ms` ❌ / `15.4 ms` ❌ | **`174 ms` ✅ / `11.0 ms` ✅（仅 `+8.6%` 税）** | **`164 ms` ✅ / `5.8 ms` ✅（仅 `+2.4%` 税）** |
| **承载 `600 QPS` 所需卡数与 3 年 TCO** | `64× H200`（`$504.0万`） | `96× H200`（`$756.0万` ❌） | **`72× H200`（`$567.0万` · 比未调优省 `$189.0万`）** | **`24× B200`（`$273.6万` · 比未调优省 `$482.4万 / -63.8%`）** |

---

## 5. 生产落地核对清单（Pre-Production Solution Architect Checklist）

- [ ] **1. 多卡机密计算必须开启 `PPCIE`（Protected PCIe / NVLink）模式而非单卡独立 `CC-On`**：确保机内 8 卡 `TP=8` 走硬件加密 NVLink，严禁跨卡通信绕回 CPU 弹跳缓冲区。
- [ ] **2. 将 TLS 终结与模型权重解密严格锁死在机密虚拟机（`CVM`）飞地内部**：外部负载均衡器（ALB/Ingress）必须配置为 **TLS 透传（TLS Passthrough）**，且 KMS 必须验证 CPU + GPU 双重远程证明报告（`Attestation Token`）后才释放解密密钥。
- [ ] **3. 在 Hopper `CC-On` 下禁用高平频 CPU-GPU 小碎块同步拷贝**：开启 CUDA Graph 捕获与预分配常驻 Bounce Buffer，将高频采样留在 GPU 显存内完成。
