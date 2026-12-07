# 企业级机密计算大模型推理（Confidential AI / GPU TEE: NVIDIA H200 / Blackwell Confidential Computing）选型指南：未聚合 PCIe 加密性能腰斩反模式 vs. PPCIE + CUDA Graph 仅 5.8% 损耗容量与 TCO 精算

> **导读 / 适用读者**：本文面向规划**金融核心信贷/量化投研、医疗基因病历分析、跨国主权云合规与“连云厂商运维人员及宿主机 Root 都无法窥探模型权重与用户 Prompt”的零信任机密计算平台**的 **Cloud & AI Solution Architect**。全文严格从**在单卡机密模式下未开启 CUDA Graph 且跨卡 `TP=4` 走 CPU 软加密中转反模式（吞吐暴跌 `-48.0%`，被迫采购 `64× H200` = `$4.61M`）vs. 生产级 `AMD SEV-SNP / Intel TDX 机密虚拟机 + NVIDIA H200/Blackwell PPCIE (Protected PCIe + NVLink 硬件加密互信) + CUDA Graph 整步捕获 + ≥256KB DMA 聚合`**出发，彻底讲透：**为什么大模型一旦把全部权重与 KV Cache 放进 GPU HBM 后，每步只需要跨 PCIe 传输极少量整数 Token ID，只要开启 `PPCIE` 与 `CUDA Graph` 就能把机密计算 TEE 性能损耗从 `48.0%` 压降至惊人的 `5.8%`（达到裸金属 `94.2%` 性能！），从而将机密推理集群从 `64× H200`（`$4.61M`）压降至 `36× H200`（`$2.59M`，3 年净省 `$2.02M / -43.8%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise Confidential AI & GPU TEE Selection: Unoptimized PCIe Bounce vs. H200 PPCIE + Coalesced DMA Sizer](./enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#497`)**：[confidential-ai-gpu-tee-h200-ppcie-encryption-lab.html](../h5/confidential-ai-gpu-tee-h200-ppcie-encryption-lab.html)
> - **独立 HTML 计算器**：[enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer.html](../reports/enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer-cards.html](../reports/enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer-cards.html)

![Enterprise Confidential AI GPU TEE Summary](../../assets/svg/enterprise-confidential-ai-gpu-tee-h200-ppcie-nvlink-encryption-tco-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（`300 QPS` 强监管机密大模型推理 · `70B FP8` · 裸金属基准 `34× H200`） | ⛔ 反模式：未开 `PPCIE` 与 `CUDA Graph` 的朴素机密计算模式 | ☁️ 方案 A：单卡机密容器（仅限 `≤14B` 小模型，无法跑跨卡 `70B/405B`） | ✅ 方案 B（推荐多卡机密大模型）：`SEV-SNP/TDX + H200/B200 PPCIE + CUDA Graph + DMA 聚合` | 架构收益 / 选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **机密计算开启后的吞吐折损率** | `-48.0%`（仅剩裸金属 `52.0%` 吞吐：每次算子下发与跨卡通信触发 CPU Bounce Buffer 加解密） | `-12.0%`（仅限单卡模型） | **`-5.8%`（保留裸金属 `94.2%` 满血吞吐！）** | **消除 `88%` 的 TEE 加密性能税** |
| **多卡 `TP=4/8` 集合通信路径** | ⛔ 绕道宿主机 CPU `SWIOTLB` 软加解密中转 | 不支持多卡 | **✅ `PPCIE` 硬件 SPDM 密钥协商 + `NVLink` 链路硬件直连加密** | **零 CPU 中转，保留高速 NVLink** |
| **模型权重与用户 Prompt 防护等级** | 内存加密 | 内存加密 | **CPU 内存（`SEV-SNP/TDX`）+ PCIe/NVLink 总线（`AES-GCM-256`）+ HBM 硬件防火墙 + 远程证明（`SKR`）全链路密态** | **云厂商 Root 亦无法窃取权重与数据** |
| **满足 `300 QPS` 所需的 `H200` 规模与 3 年 TCO** | `64× H200`（**`$4.61M`**） | N/A | **`36× H200`（`$2.59M`）** | **3 年立省 `$2.02M`（`-43.8%` / `28` 卡）** |

---

## 二、生产落地 Checklist

- [ ] **多卡模型强制开启 `PPCIE`（Protected PCIe）模式**：部署 `70B / 405B / 671B` 多卡模型时，必须在 GPU 硬件固件开启 `PPCIE` 模式，通过 SPDM 协议在 8 张 GPU 与 NVSwitch 之间建立硬件互信会话，严禁退化为 CPU Bounce Buffer 跨卡转发；
- [ ] **强制开启 `CUDA Graph`（消除逐算子加密握手）**：在 `vLLM / TensorRT-LLM` 中强制开启整步 `CUDA Graph` 捕获，把单次 Decode Step 的数百次 Kernel Launch 合并为 1 次加密指令流下发；
- [ ] **双硬件远程证明与安全密钥释放（Attested Key Release）**：容器启动时先拉取密文 `SafeTensors` 镜像，必须同时通过 `CPU (AMD SEV-SNP / Intel TDX)` 与 `GPU (NVIDIA NRAS)` 双重硬件签名校验后，才由企业 KMS 释放 `AES-256` 解密密钥至 Enclave 内存内解密入 HBM。
