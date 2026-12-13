# 企业级智能体实时安全护栏（`Prompt Shield vs. Llama-Guard-3 vs. DeBERTa`）与机密计算（`NVIDIA Confidential GPU TEE`）选型及容量精算指南（`#961`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-ai-guardrails-confidential-gpu-tee-961-faq.en.md`)](enterprise-ai-guardrails-confidential-gpu-tee-961-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#576`)**: **[打开并行投机护栏 4.2ms 延迟计算器、Prompt Shield vs Llama-Guard-3 矩阵与 H200/Blackwell 机密计算 TEE 损耗沙盘](../h5/ai-guardrails-confidential-gpu-tee-961-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-ai-guardrails-confidential-gpu-tee-961-sizer.html](../reports/enterprise-ai-guardrails-confidential-gpu-tee-961-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-ai-guardrails-confidential-gpu-tee-961-cards.html](../reports/enterprise-ai-guardrails-confidential-gpu-tee-961-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [AI 网关双层架构 (`#937`)](enterprise-ai-gateway-five-stack-gie-kv-router-937-faq.md) · [五大场景 SLA 与 P99 尾延迟 (`#935`)](enterprise-five-scenario-sla-ttft-tpot-itl-goodput-935-faq.md)

![Enterprise AI Guardrails & Confidential GPU TEE Summary](../../assets/svg/enterprise-ai-guardrails-confidential-gpu-tee-961-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

当金融机构、政务或医疗平台上线对外大模型客服与内部高敏智能体时，安全合规团队往往要求 **“所有输入和输出必须经过安全护栏（越狱检测、PII 脱敏、合规审查）且核心模型需运行在硬件可信执行环境（`GPU TEE`）内”**。然而，错误的护栏串联方式会直接毁掉在线体验并烧穿算力预算：
1. **“串行阻塞调用 `8B/70B` 护栏模型”让首字延迟（`TTFT`）暴涨 `+320 ms`，且白烧 `24× H200 ($1.73M)`**：
   - 如果先调一次 `Llama-Guard-3-8B` 审完输入（耗时 `160 ms`）再去触发主模型 Prefill，等主模型全部生成完再调一次 `Llama-Guard-3-8B` 审输出（耗时 `160 ms` 且彻底丧失流式吐字体验！），不仅延迟翻倍，在 `300 QPS` 下仅为了跑护栏就要额外买 **`24× H200 ($1.73M)`**！
2. **机密计算（`Confidential GPU TEE`）盲目开启未调优的 PCIe 软件加密弹跳缓冲，吞吐暴跌 `34.0%`**：
   - 在 H100/H200 上开启 `CC-On` 时，主机 CPU TEE（AMD SEV-SNP / Intel TDX）与 GPU TEE 之间的每次 PCIe 拷贝若逐小包做 AES-GCM 加解密，会把大模型吞吐拉低 `34%`；必须通过 **合并大块 DMA Bounce Buffer + 启用 `Blackwell TDISP/SPDM 线速硬件内联加密（NVLink + PCIe 原生加密）`** 将 TEE 损耗压至 **`4.2%`**！

**三大黄金选型与定容铁律（将护栏附加延迟从 `320 ms` 压至 `4.2 ms`，护栏卡数从 `24× H200` 压至 `2× L40S`，3 年净省 `$1.69M / -97.6%`）**：
1. **输入侧“双闸门投机并行架构（`Speculative Parallel Input Guard`）”**：
   - **第一闸门（网关侧同步 `< 4.2 ms`）**：使用轻量 `ONNX INT8 DeBERTa-v3-180M + Presidio 正则/NER` 直接拦截 `92%` 的显式越狱指令与明文身份证/银行卡号；
   - **第二闸门（与主模型 Prefill `100% 并发投机执行`，`0 ms` 额外等待！）**：将深度语义审查请求异步发往 **`2× L40S` 上的 `Llama-Guard-3-8B FP8`**，**与此同时主模型（`H200`）立即开始算 Prefill**；只要在主模型吐出第 1 个词（`180 ms`）之前护栏返回 `SAFE`（仅需 `65 ms`），即可零等待放行首字；若判定 `UNSAFE` 则瞬间丢弃主模型首字并返回安全兜底话术！
2. **输出侧“20-Token 异步滑窗流式审计（`Async Sliding-Window Stream Audit`）”**：
   - 保持主模型 `SSE` 零延迟流式向客户端吐字，同时旁路每攒满 **`20` 个输出 Token（约半句话）** 异步送入 `2× L40S` 护栏做增量扫描；一旦检测到违规苗头，在 `15 ms` 内截断 SSE 流并撤回前端当前句子！

| 评估指标（`300 QPS` 企业级在线对话 · 含输入/输出双向安全审查） | ⛔ 串行阻塞 `Llama-Guard-3-8B`（审完输入才算主模型 + 攒满整段才审输出） | ⚠️ 仅用规则/正则过滤（快，但防不住编码绕过与多轮语义越狱） | ✅ 网关 `4.2ms DeBERTa` + 主模型并行投机 `2×L40S Llama-Guard` + `20-Token` 流式滑窗 | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **护栏给在线首字延迟 (`TTFT`) 增加的额外等待** | **`+320 ms`**（串行阻塞两次推理 + 破坏流式吐字） | `+1.5 ms` | **`+4.2 ms`（快 `76.2×`，第二闸门与主模型 Prefill 完全重叠隐藏！）** | **兼顾大模型深度语义防御与极致低延迟** |
| **越狱/提示词注入拦截率 (`Jailbreak Recall`)** | `96.8%` | `48.5%`（易被 Base64/多语言绕过） | **`97.4%`（`DeBERTa` 特征过滤 + `Llama-Guard-3` 语义判别双保险）** | **通过金融级红队（Red-Teaming）验收** |
| **护栏专用 GPU 规模与 3 年总 TCO** | `24× H200`（**`$1.73M`**） | `$0`（但面临重大合规罚款风险） | **`2× L40S`（`$0.042M`）** | **省去 `24` 张 H200，3 年净省 `$1.69M (-97.6%)`** |

---

## ⚖️ 二、四大企业级 AI 安全护栏与机密计算方案横向选型矩阵（4-Stack Matrix）

| 评估维度 | **自建双层护栏 (`ONNX DeBERTa + L40S Llama-Guard-3`)** | **`Azure AI Content Safety + Prompt Shield`** | **`NVIDIA NeMo Guardrails` (Colang 轨道路由)** | **硬件级机密计算 (`NVIDIA H200 / Blackwell GPU TEE`)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心防护层级** | **应用层输入防越狱 + 输出合规流式审计 + PII 脱敏** | **托管云端防直接/间接注入（Spotlighting）与有害内容分类** | 对话话题边界控制（限制机器人只聊金融业务、拒答闲聊） | **物理内存/显存加密 + 远程证明（防云厂商管理员/宿主机偷看权重与明文）** |
| **在线延迟与成本** | **`+4.2 ms`（投机并行）· `2×L40S ($0.042M/3yr)`** | `+25~45 ms` · 按千字符计费 | 若串行多次调 LLM 延迟高达 `+400 ms`（需改用向量轨道） | H200 单卡 `CC-On` 损耗 `4.2%~7.5%`；**Blackwell NVLink TEE 损耗 `< 3%`** |
| **架构师首选适用场景** | **高并发私有化/混合云推理底座的标准零延迟护栏标配** | **运行在 Azure OpenAI / APIM 上的企业免运维合规首选** | 需要严格限制行业专有名词与固定对话流程的垂域客服 | **医疗基因、主权金融、核心商业机密上公有云/第三方算力池的硬件底线** |

---

## 🏗️ 三、主模型与护栏“投机并行发射”+ `20-Token` 流式滑窗参考架构（Reference Architecture）

```mermaid
flowchart LR
    User["用户请求"] --> Gate1["1. 网关同步快筛 (CPU ONNX · 4.2ms)<br/>① Presidio 掩码替换 PII (身份证➔[ID_1])<br/>② DeBERTa-v3 拦截 92% 已知越狱模板"]

    Gate1 ==>|"双路同时并发 (0ms 等待!)"| Main["2A. 主模型池 (H200 vLLM/SGLang)<br/>立即启动长上下文 Prefill (耗时 ~180ms)<br/>首 Token 生成后等待 Gate2 绿灯信号 (<0.5ms)"]
    Gate1 -.->|"异步旁路并发"| Gate2["2B. 深度语义护栏池 (2× L40S)<br/>Llama-Guard-3-8B FP8 (仅需 65ms 完成判定)<br/>若 UNSAFE 立即发 Cancel 丢弃主模型首词!"]

    Main -->|"Gate2=SAFE 放行 SSE 流"| Stream["3. 流式输出缓冲与 20-Token 异步滑窗<br/>边向用户流式吐字，边每 20 词送 2×L40S 复核<br/>发现违规 15ms 内熔断撤回"]
```

---

## ✅ 四、上线前核对清单（Pre-Production Checklist）

- [ ] **严禁把 `8B+` 大模型护栏串行挡在主模型 Prefill 之前**——必须在网关完成 `4 ms` 轻量脱敏后，将主模型 Prefill 与 `Llama-Guard` 并发启动（利用主模型 `150~250 ms` 的 Prefill 时间窗完全掩盖护栏的 `65 ms` 耗时！）；
- [ ] **脱敏采用“双向占位符还原（`Vaulted Tokenization`）”**：网关将真实姓名/卡号替换为 `[PERSON_1]` / `[ACCT_1]` 发给大模型，大模型推理完流式返回 `[ACCT_1]` 时由网关实时还原给合法持有人，确保大模型显存与日志里永不出现明文隐私；
- [ ] **开启 `GPU TEE (CC-On)` 时，在推理引擎预分配固定大块 `Pinned Bounce Buffer`（避免按页频繁加解密）**，多卡机密推理优先选用支持原生 `NVLink 硬件线速加密` 的 **Blackwell `B200 / GB200`**。
