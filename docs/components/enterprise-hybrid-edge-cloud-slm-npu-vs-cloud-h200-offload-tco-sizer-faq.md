# 企业级端云协同混合 AI（Hybrid Edge-Cloud AI: AI PC NPU/iGPU 端侧 SLM + 云端 H200）与万端智能办公选型指南：100% 流量上云反模式 vs. 65% 本地零成本分流精算

> **导读 / 适用读者**：本文面向规划**数万台企业员工 AI PC 办公助手、零售门店智能 POS 终端、车载/工厂离线语音交互以及端云混合 AI 网关**的 **Cloud & AI Solution Architect**。全文严格从**将全集团 `50,000` 台终端的邮件润色、会议纪要整理、屏幕 OCR 与本地表格公式生成 `100%` 发往中心机房 `H200` 反模式（烧掉 `64× H200` = `$4.61M`，且早高峰登录风暴引发排队）vs. 主流端侧推理运行时选型（`ONNX Runtime GenAI + Windows ML` / `Llama.cpp Metal` / `WebGPU`）vs. 生产级 `65% 端侧 45+ TOPS NPU/iGPU 本地闭环 (Phi-4-mini-3.8B / Qwen2.5-7B-INT4, 85ms TTFT, $0 云成本) + 35% 复杂跨库 RAG/推理升级云端 20×H200`**出发，彻底讲透：**为什么企业 IT 已经花钱采购了 `50,000` 台自带 `45+ TOPS NPU` 的终端设备（合计蕴含 `2.25 ExaOPs` 免费端侧算力！），却还把简单润色与本地隐私文件全部传上云烧 `H200`？如何通过端云混合分流将加权首字延迟从 `620ms` 压至 `180ms`（快 `3.44×`），并将中心云端 `H200` 集群从 `64` 张压降至 `20` 张（3 年净省 `$3.17M / -68.8%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise Hybrid Edge-Cloud AI Selection: 100% Cloud LLM vs. Client NPU/iGPU SLM Offload + Cloud H200 Sizer](./enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#498`)**：[hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-lab.html](../h5/hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-lab.html)
> - **独立 HTML 计算器**：[enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer.html](../reports/enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer-cards.html](../reports/enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer-cards.html)

![Enterprise Hybrid Edge-Cloud AI Summary](../../assets/svg/enterprise-hybrid-edge-cloud-slm-npu-vs-cloud-h200-offload-tco-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（`50,000` 台企业终端 · 聚合峰值 `1,000 QPS` 办公/门店 AI 负载） | ⛔ 反模式：100% 请求通过 VPN 发往中心云端 `70B H200` | ☁️ 方案 A：云端小模型 API（仍需公网传输与云端算力费） | ✅ 方案 B（推荐端云协同）：`65% 端侧 NPU/iGPU 3.8B–7B INT4 本地闭环 + 35% 云端 20×H200` | 架构收益 / 选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **加权平均首字延迟（Weighted TTFT）** | `620.0 ms`（含 VPN 加密传输 + 网关 + 云端排队） | `310.0 ms` | **`180.0 ms`（`65%` 本地任务 `85ms` 零网络延迟秒回！）** | **响应提速 `3.44×`（`-71.0%`）** |
| **早高峰 09:00 收件箱摘要风暴抗压能力** | ⛔ 5 万人同时开机汇总未读邮件直接打爆云端 PTU/GPU | 需额外购买突发配额 | **✅ 每位员工用自己的笔记本 NPU 本地汇总未读邮件（云端 `0` 并发冲击！）** | **彻底削平企业早高峰浪涌** |
| **本地未公开财报/屏幕截图隐私保护** | ⛔ 原始文件被迫上传云端 | ⛔ 被迫上传云端 | **✅ 机密草稿与屏幕上下文 `100%` 留在终端本地内存闭环处理** | **零数据出端 + 100% 离线可用** |
| **中心云端 `H200` 规模与 3 年 TCO** | `64× H200`（**`$4.61M`**） | `$2.20M` | **`20× H200`（`$1.44M`，端侧算力复用现有办公电脑 `$0` 新增 CapEx）** | **3 年立省 `$3.17M`（`-68.8%`）** |

---

## 二、主流端侧大模型推理引擎（Edge SLM Runtime）横向选型矩阵

| 评估维度 | **ONNX Runtime GenAI + Windows ML** | **Llama.cpp / Ollama (`GGUF`)** | **WebLLM / Transformers.js (`WebGPU`)** | **ExecuTorch / CoreML / QNN** |
| :--- | :--- | :--- | :--- | :--- |
| **硬件加速后端** | **自动路由 Intel/AMD/Qualcomm NPU + DirectML GPU** | Apple Silicon Metal / AVX-512 / Vulkan / CUDA | **浏览器原生 `WebGPU`（零客户端安装！）** | iOS Neural Engine / Android Snapdragon NPU |
| **最佳模型与量化格式** | **`Phi-4-mini-3.8B / Qwen2.5-7B INT4 AWQ` (`~2.4–4.2 GB`)** | `Q4_K_M GGUF` | `4-bit q4f16_1` WebGPU 分片缓存 | `INT4 / INT8` 移动端专精算子 |
| **企业生产推荐场景** | **Windows 企业级 AI PC 统一分发与 NPU 省电后台常驻首选** | **MacBook 研发团队与跨平台桌面客户端首选** | **企业内部 Web 门户免安装直接调用员工显卡跑轻量润色** | 移动 App 现场巡检与离线语音 |

---

## 三、生产落地 Checklist

- [ ] **盘活沉没成本（Sunk-Cost NPU Harvesting）**：将单文档摘要、邮件续写、会议转录洗稿、本地 Excel 公式生成、UI 意图分类等 **`65%` 高频轻量任务下沉至终端自带的 `NPU / iGPU`（运行 `3.8B–7B INT4` SLM）**；
- [ ] **端侧隐私与复杂度路由器**：在客户端 SDK 内置路由规则——凡是标记为“机密未发布”的本地文件或离线状态强制本地 NPU 闭环；只有需要检索企业中央知识库（`#858`）或复杂多步推理（`35%` 流量）时才上云调用 `20× H200`；
- [ ] **后台空闲静默预下载权重**：通过企业终端管理工具（Intune / Jamf）在午休空闲时段通过局域网 P2P 分发 `2.4 GB` 的 `INT4 ONNX/GGUF` 权重包。
