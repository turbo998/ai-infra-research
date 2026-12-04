# 企业级机密计算与零信任隐私推理（Confidential AI, NVIDIA H200 CC-On TEE, Intel TDX & Encrypted Model IP）选型与容量算卡指南：`同态加密/MPC` vs. `朴素 CC-On（-34% 损耗）` vs. `TDX + H200 CC-On + GPU 内采样与聚合 DMA（仅 5.8% 损耗）`

> **Language / 语言**: **简体中文** | [English](./enterprise-confidential-ai-tee-h200-cc-tdx-encrypted-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/confidential-ai-tee-h200-cc-tdx-encrypted-lab.html) · [🧮 HTML 交互容量计算器](../reports/enterprise-confidential-ai-tee-h200-cc-tdx-encrypted-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-confidential-ai-tee-h200-cc-tdx-encrypted-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_confidential_ai_tee_h200_cc_tdx_encrypted_sizer/README.md)

![企业级机密计算与零信任隐私推理架构总结图](../../assets/svg/enterprise-confidential-ai-tee-h200-cc-tdx-encrypted-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速读）

| 评估维度 | 方案 A：纯密码学全同态加密 / 安全多方计算（`FHE / MPC`） | 方案 B：开启 `NVIDIA H200 CC-On` 但沿用默认推理管线（频繁小包 PCIe 拷贝 + CPU 端词表采样） | 方案 C（生产推荐）：**`Intel TDX / AMD SEV-SNP` + `NVIDIA H200 CC-On` + `100% GPU 内词表采样` + `4MB 聚合加密 DMA 缓冲`** |
| :--- | :--- | :--- | :--- |
| **适用业务场景** | 极低频 `<10M` 参数传统风控回归树（大模型完全不可用） | 刚开启公有云 Confidential GPU VM（如 `Azure ND H200 v5 CC`）但未做传输调优 | **主权基金量化核心策略、医疗基因组分析、军工/政务云租用、以及商业 ISV 将价值 `$5,000万` 的私有微调模型部署至客户第三方机房防窃取（`300 QPS`）** |
| **宿主机 Root / 云管 Hypervisor 防护** | 数学级零泄露（但算不动） | `100%` 硬件隔离（CPU 内存由 `TDX` 加密，GPU `HBM3e` 由硬件防火墙隔离） | **`100%` 零信任硬件级防护（宿主机 Root、云厂商运维与物理拔盘均 `0.0%` 接触明文模型权重或客户 Prompt）** |
| **开启机密计算后的吞吐损耗率** | **慢 `>1,000×`（`45 秒/词`，彻底不可用）** | **`-34.0%` 吞吐暴跌**（每步 `512KB` Logits 经 PCIe `SWIOTLB` 弹跳缓冲区反复 `AES-GCM-256` 加解密） | **仅 `-5.8%` 损耗（损耗削减 `-28.2 pts`，达到裸金属性能的 `94.2%`！）** |
| **承载 `300 QPS` 所需 `H200` 规模** | 无法承载 | **`48× H200`**（为弥补 `34%` 加密吞吐折损被迫多买 16 张 H200） | **`32× H200`（省卡 `-33.3%`，仅比明文裸金属多预留 `<6%` 算力水位）** |
| **3 年总拥有成本 (`3-Year TCO`)** | N/A | **`$378.0万`** | **`$252.0万`（3 年净省 `$126.0万 / -33.3%`，且 100% 锁死核心模型资产 IP）** |

> **架构师一句话定乾坤**：在金融量化、医疗基因与商业软件交付中，架构师常面对两套双向零信任诉求：① **客户不信任云厂商运维（严禁宿主机 Hypervisor 偷看明文 Prompt 与 KV Cache）**；② **模型厂商（ISV）不信任私有化客户的机房管理员（严禁客户 Root 账号直接 `docker cp` 拷走耗资数千万训练的私有模型权重）**！依赖 `Intel TDX / AMD SEV-SNP`（CPU 机密虚拟机 CVM）配合 **`NVIDIA H100/H200 Confidential Computing (CC-On)`** 是目前唯一能跑通百亿/千亿大模型的硬件可信执行环境（TEE）。但新手直接打开 `CC-On` 往往会遭遇 **`-34.0%` 的吞吐断崖式下跌**——根源在于开启 `CC-On` 后，GPU 无法直接 DMA 访问加密的 CPU 内存，每次跨 PCIe 传输都必须经过明文共享弹跳区（`SWIOTLB Bounce Buffer`）由 CPU 与 GPU 拷贝引擎（Copy Engine）执行 **`AES-GCM-256` 加解密与完整性校验**！只要遵守 **两条机密推理调优铁律**：① **将 Top-P/Top-K 词表采样与 `XGrammar` 掩码计算 `100%` 下沉至 GPU HBM3e 内部完成（每步仅跨 PCIe 传回 `4 Bytes` 的最终 Token ID，而非 `512 KB` 的全词表 Logits！）**；② **将多请求 Prompt 输入合并为 `4 MB` 预分配大块连续加密 DMA 帧一次性投递**，即可将 TEE 机密计算损耗从 `34.0%` 压至微不足道的 **`5.8%`**，使 `300 QPS` 集群规模从 `48× H200` 降至 **`32× H200`（净省 `$126.0万`）**！

---

## 2. 端到端硬件机密计算架构与 PCIe 弹跳损耗手算公式（SA Sizer）

```mermaid
flowchart LR
    subgraph Attest["1. 双芯远程证明与模型密钥解封 (Remote Attestation)"]
        C["客户端 / 模型商 KMS<br/>校验 TDX Quote + GPU SPDM 证书"] -->|"验证通过后仅向 Enclave 内存<br/>下发 AES-256 解密密钥 (DEK)"| CVM["Intel TDX / AMD SEV-SNP 机密虚拟机<br/>内存硬件全加密 · 宿主机 Root 不可见"]
    end

    subgraph Bounce["2. SWIOTLB 加密弹跳通道 (AES-GCM-256 over SPDM)"]
        CVM -->|"❌ 朴素管线: 每步回传 512KB Logits ➔ 损耗 34%<br/>✅ 调优管线: 4MB 聚合输入 + 仅回传 4B Token ID"| BB[["PCIe 加密弹跳缓冲区 (Bounce Buffer)<br/>AES-GCM-256 加解密 + 认证标签校验"]]
    end

    subgraph GPU["3. NVIDIA H200 CC-On 硬件安全飞地 (损耗仅 5.8%)"]
        BB --> H["H200 GPU (CC-On / PPCIE 模式)<br/>• 硬件防火墙锁死 HBM3e (外部 JTAG/PCIe 禁止直读)<br/>• 权重在 HBM 内解密长驻 · 采样与 XGrammar 100% 在卡内完成<br/>• 32× H200 满血承载 300 QPS (省 16 张卡 = $126万)"]
    end
```

### 2.1 为什么“把词表采样留在 GPU 内”能救回 `28.2%` 的机密计算吞吐？
1. **朴素推理管线在 `CC-On` 下的 PCIe 加解密瓶颈**：
   - 设词表大小 $V = 128,256$（`BF16` 为 `256.5 KB`/词，批次 $B = 36$ 时每步产生的 Logits 张量为 $36 \times 256.5\text{ KB} = \mathbf{9.23\text{ MB/步}}$）。
   - 如果将 Logits 拷回 CPU 做 Python 后处理或正则状态机更新，每秒 `65` 步解码意味着单卡每秒要通过 `SWIOTLB` 弹跳缓冲区加解密搬运 **`600 MB/s`** 的碎块张量，引发高达 `6.5 ms/步` 的 CPU-GPU 同步等待，整体吞吐暴跌 **`-34.0%`**！
2. **全卡内采样 + 聚合 DMA 帧调优手算**：
   - 将温度缩放、Top-P 核采样与 `XGrammar` 位掩码 `100%` 留在 GPU HBM 内执行，每步解码向 CPU 回传的仅是 $36 \times 4\text{ Bytes} = \mathbf{144\text{ Bytes}}$ 的整数 Token ID（数据量暴降 **`-99.998%`**！），单步 `AES-GCM` 传输耗时从 `6.5 ms` 缩至 **`0.18 ms`**，端到端吞吐损耗压至 **`5.8%`**！

---

## 3. 四大隐私与机密推理技术路线选型决策矩阵

| 技术方案 | 防护边界 (防云厂商 / 防机房管理员) | 大模型吞吐损耗 | `300 QPS` 所需 `H200` | 3 年总 TCO | 架构师选型裁决 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. 明文裸金属 / 普通云主机 (`CC-Off`)** | 无硬件内存加密（宿主机 Root 可 dump 内存） | `0.0%` (基准) | `30× H200` | `$236.3万` | 适合企业自有高安全内网机房自研模型 |
| **2. 全同态加密 / 多方安全计算 (`FHE / MPC`)** | 纯密码学保护 | **慢 `>1,000×`** | 不可行 | 不可行 | **严禁用于百亿级生成式大模型实时推理** |
| **3. 朴素开启 `H200 CC-On` (未优化 PCIe 传输)** | 硬件级 CPU+GPU 双飞地保护 | **`-34.0%`** | `48× H200` | `$378.0万` | 安全达标但因碎块 DMA 弹跳多花 `$126万` 冤枉钱 |
| **4. 调优 `TDX + H200 CC-On` (卡内采样 + 聚合 DMA)** | **硬件远程证明 + 磁盘/内存/PCIe/HBM 全链路加密** | **仅 `-5.8%`** | **`32× H200` (`-33.3%`)** | **`$252.0万` (省 `$126万`)** | **金融/政务上云与商业私有模型 IP 交付唯一生产标准** |

---

## 4. 生产落地核对清单（Pre-Production Architecture Checklist）

- [ ] **开机强制双芯远程证明（Dual Attestation）**：业务容器启动脚本必须先调用 `NVIDIA Attestation SDK (NRAA)` 联合验证 `CPU TDX Quote` 与 `GPU SPDM Measurement`，验证通过后才从 KMS 拉取模型解密密钥至内存 tmpfs。
- [ ] **禁用一切将 Logits 拷回 CPU 的自定义 `LogitsProcessor`**：确保所有采样、惩罚项（Repetition Penalty）与结构化语法掩码均在 GPU Tensor 上原位完成。
- [ ] **多卡机密并行启用 `PPCIE` 模式**：在 8 卡 `NVLink` 节点跑 `TP=8` 机密模型时，启用 NVIDIA `Protected PCIe (PPCIE)` 模式并在启动阶段预生成 AES-GCM 计数器掩码池，使 NVLink 通信加密与矩阵计算完全重叠。
