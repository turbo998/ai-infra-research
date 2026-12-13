# 企业级私有代码辅助与自主研发智能体（`Enterprise Coding Copilot & Autonomous SWE Agent`）平台选型与三层异构容量精算指南（`#959`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-coding-copilot-swe-agent-3tier-959-faq.en.md`)](enterprise-coding-copilot-swe-agent-3tier-959-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#574`)**: **[打开 5,000 人研发团队三层异构配卡计算器、300ms 敲键防抖与 FIM/Chat/SWE-Agent 选型沙盘](../h5/coding-copilot-swe-agent-3tier-959-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-coding-copilot-swe-agent-3tier-959-sizer.html](../reports/enterprise-coding-copilot-swe-agent-3tier-959-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-coding-copilot-swe-agent-3tier-959-cards.html](../reports/enterprise-coding-copilot-swe-agent-3tier-959-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [投机解码 MTP/EAGLE-3/PLD (`#941`)](enterprise-speculative-decoding-mtp-eagle3-pld-alpha-941-faq.md) · [开源模型家族与并行选型 (`#932`)](enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq.md)

![Enterprise Coding Copilot & SWE Agent 3-Tier Sizer Summary](../../assets/svg/enterprise-coding-copilot-swe-agent-3tier-959-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

当军工、芯片设计、核心金融或大型车企为 **`5,000` 名内部研发工程师** 建设代码不出域的私有化 AI 研发助手时，最常见的致命误区是 **“部署一套 `70B/235B` 大模型混跑所有 IDE 请求”**——结果既把 `P95 Tab 补全延迟` 拖慢到 **`420 ms`**（远超程序员敲键流 `< 150 ms` 的生理极限，导致 `62%` 的补全提示还没弹出来程序员就已经敲完下一个字母了！），又白白烧掉 **`96× H200 ($6.91M)`**！

**三大黄金解耦与定容铁律（将集群从 `96× H200 ($6.91M)` 压至 `8× L40S + 16× H200 ($1.30M)`，3 年净省 `$5.61M / -81.2%`）**：
1. **IDE 端强制实施 `300 ms 敲键防抖（Keystroke Debounce）+ 10 ms 在途请求瞬时取消（Cancel-on-Type）`**：
   - 程序员连续快速打字时，每敲一个键都发请求会让 **`72%` 的在途生成作废**；在 IDE 插件侧设置 **`250~300 ms` 停顿防抖**，并在敲下新字符的瞬间通过 HTTP/2 Stream Reset 释放服务端 `vLLM/SGLang` 的 KV 槽位，直接砍掉 **`68%` 的无效算力消耗**！
2. **严格按 `82% : 14% : 4%` 流量二八定律实施“三层异构模型池解耦（`3-Tier Coding Pool`）”**：
   - **Tier-1 行间 `Tab` 补全池（占 `82%` 请求，SLA `< 150 ms`）**：部署在 **`8× L40S`** 上运行 **`Qwen2.5-Coder-7B/14B FP8`**，并开启 **`0 GB` 显存开销的 `PLD（Prompt Lookup Decoding，基于当前文件 N-gram 匹配 α=0.84）` 投机解码**——将 `P95 FIM 延迟` 从 `420 ms` 压至 **`115 ms`（快 `3.65×`）**，代码采纳率飙升 `+14.8 pts`！
   - **Tier-2 跨文件架构问答与重构池（占 `14%` 请求，SLA `TTFT < 500 ms`）**：部署在 **`8× H200`** 上运行 **`Qwen2.5-Coder-32B / DeepSeek-V3`**，结合 **`Tree-sitter AST 仓库符号调用图（Repo-Map，仅注入 2,400 Token 函数签名骨架而非塞入几十个完整源码文件）`**，使 `Radix Prefix Cache` 命中率高达 **`91%`**！
   - **Tier-3 自主修 Bug / 跑单测 `SWE-Agent` 池（占 `4%` 异步任务）**：部署在 **`8× H200`** 上运行 **`DeepSeek-R1/V3 671B` 或 `Qwen3-235B`**，配套 **`Firecracker MicroVM` 毫秒级安全隔离 CI 测试沙箱**。

| 评估指标（`5,000` 名研发人员 · 代码完全不出内网） | ⛔ 单一大模型混跑（`70B/235B` 统一处理 FIM + Chat + Agent，无防抖） | ⚠️ 单一 `32B` 模型池（未拆出轻量 L40S FIM 专池） | ✅ 三层异构底座（`8×L40S 14B+PLD FIM` + `16×H200 AST Chat & SWE-Agent`） | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **IDE `Tab` 行间补全延迟 (`P95 FIM Latency`)** | **`420 ms`**（严重卡顿，打断编码心流） | `260 ms` | **`115 ms`（快 `3.65×`，稳进 `< 150 ms` 黄金手感线）** | **代码补全采纳率从 `21.4%` 升至 `36.2%`** |
| **连续打字产生的无效请求算力浪费** | **`72.0%`**（无防抖、无在途取消） | `45.0%` | **`< 6.0%`（`300 ms` 客户端防抖 + `10 ms` 服务端 KV 瞬时回收）** | **过滤 `68%` 敲键废流量** |
| **跨文件问答上下文组织与前缀缓存命中率** | 暴塞打开的 20 个文件（命中率 `28%`） | 向量切片检索（破坏代码结构，命中率 `52%`） | **`Tree-sitter AST Repo-Map` 静态骨架在前（命中率 `91%`）** | **兼具全局视野与极致缓存** |
| **所需 GPU 总规模与 3 年总 TCO** | `96× H200`（**`$6.91M`**） | `56× H200`（`$4.03M`） | **`8× L40S + 16× H200`（`$1.30M`）** | **3 年净省 `$5.61M (-81.2%)`** |

---

## ⚖️ 二、企业级研发 AI 平台三大建设模式横向选型矩阵（SaaS vs. Hybrid vs. Air-Gapped）

| 建设模式与代表方案 | 数据安全与主权边界 | `Tab` 补全与 `SWE-Agent` 体验 | `5,000` 人 3 年总成本 | 架构师首选适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 全托管商业 SaaS（`GitHub Copilot Enterprise`）** | 承诺不拿企业代码训基座、支持 GitHub 仓库原生知识库索引，但 Prompt 需经公有云推理端点 | **⭐⭐⭐⭐⭐ 开箱即用行业标杆**（免运维，自动随最新旗舰模型演进） | `$7.02M`（`$39/人/月 × 5,000 人 × 36 月`） | **允许合规访问公有云的互联网、跨国外企与敏捷软件团队首选** |
| **2. 云端托管 + 本地代理混合（`Continue / Cline + Azure PTU`）** | 代码经企业专属ExpressRoute/专线发往租户独享云端 PTU，不落盘 | ⭐⭐⭐⭐ | `$2.85M` | **已采购企业云专区、希望免硬件运维的大中型企业** |
| **3. 纯内网三层异构自建（`8×L40S FIM + 16×H200 Chat/SWE-Agent`）** | **⭐⭐⭐⭐⭐ 100% 物理断网/数据零出域** | **⭐⭐⭐⭐⭐（`115 ms` FIM + `AST Repo-Map` + 本地 CI 沙箱）** | **`$1.30M`（硬软件总 TCO）** | **核心芯片研发、军工涉密、国有金融核心系统等严禁代码出内网的场景** |

---

## 🏗️ 三、三层异构代码底座（`FIM + AST Chat + SWE-Agent`）参考架构（Reference Architecture）

```mermaid
flowchart TB
    IDE["5,000 名工程师 IDE 插件<br/>① 300ms 敲键防抖 (过滤 68% 废请求)<br/>② 继续打字 10ms 发送 Cancel 释放 KV"] --> Router["企业研发 AI 网关 (按请求类型三路分流)"]

    Router -->|"82% 流量: 行间 Tab 补全 (FIM)"| T1["Tier-1 极速 FIM 池 (8× L40S)<br/>Qwen2.5-Coder-7B/14B FP8 + 0GB PLD 投机解码<br/>前文/后文 N-gram 命中 α=0.84 ➔ P95 = 115 ms!"]

    Router -->|"14% 流量: 跨文件问答与重构"| T2["Tier-2 仓库级 Chat 池 (8× H200)<br/>块0: Tree-sitter AST Repo-Map 符号图 (91% 命中 Radix 缓存)<br/>块1: 当前编辑文件 AST 完整语法块"]

    Router -->|"4% 流量: 异步修 Bug / 补单测"| T3["Tier-3 自主 SWE-Agent 池 (8× H200)<br/>DeepSeek-V3/R1 或 Qwen3-235B MoE<br/>联动 Firecracker MicroVM 自动跑 pytest/mvn 验证闭环"]
```

---

## ✅ 四、上线前核对清单（Pre-Production Checklist）

- [ ] **物理隔离 `FIM` 池与 `Chat/Agent` 池**：绝不允许一个 `32K` Token 的长代码审查请求去抢占 `Tab` 补全的 GPU，否则一次长 Prefill 就会让全公司程序员的 Tab 补全卡顿半秒；
- [ ] **在 `Tier-1 FIM` 池强制开启 `PLD（Prompt Lookup Decoding）`**——因为程序员写代码时 `80%+` 的变量名、函数名和结构都在当前文件的上下文中出现过，`0 GB` 显存开销即可白捡 `2.4×` 解码提速；
- [ ] **用 `Tree-sitter AST` 语法树切块取代固定字数切片**，确保不会把一个函数或类从中间硬生生切断。
