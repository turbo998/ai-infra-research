# 企业级浏览器与桌面操作智能体（Computer-Use / GUI Agent & Headless Browser Fleet）选型及容量算卡指南：`商业 Browser Cloud (Browserbase / Steel)` vs. `全截图高分 VLM 循环` vs. `DOM 无障碍树优先（82% A11y-Tree）+ Set-of-Marks 视觉锚点（18% SoM VLM）`

> **Language / 语言**: **简体中文** | [English](./enterprise-computer-use-gui-browser-agent-a11y-som-vlm-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/computer-use-gui-browser-agent-a11y-som-vlm-lab.html) · [🧮 HTML 交互容量计算器](../reports/enterprise-computer-use-gui-browser-agent-a11y-som-vlm-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-computer-use-gui-browser-agent-a11y-som-vlm-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_computer_use_gui_browser_agent_a11y_som_vlm_sizer/README.md)

![企业级浏览器与桌面操作智能体架构总结图](../../assets/svg/enterprise-computer-use-gui-browser-agent-a11y-som-vlm-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速读）

| 评估维度 | 方案 A：商业托管 Browser Cloud（`Browserbase / Steel $0.10/会话时`）+ 公有云 Computer-Use 视觉 API | 方案 B：纯视觉“每步全屏截图喂 72B VLM + 裸猜 `[x,y]` 像素坐标”同构集群 | 方案 C（生产推荐）：**`82%` 裁剪无障碍树直通（`8×H200` `32B`）+ `18%` `OmniParser` 视觉标号（`4×L40S SoM` + `8×H200 VLM`）+ 自建 K8s 浏览器沙箱池** |
| :--- | :--- | :--- | :--- |
| **适用业务场景** | 外部公开网页低频抓取（`<50` 并发会话）、无内网登录态的小型自动化 | 缺乏 DOM 接口的纯远程桌面录制回放研究原型 | **新一代 AI RPA 替代：内网老旧 SAP/ERP 录单、税务/海关网报、银企直联核对、供应商门户协同（`2,000` 并发浏览器/桌面会话 · 峰值 `150 步/秒` · 每任务 `12` 步）** |
| **12 步复杂 GUI 任务一次成功率** | `84.5%`（纯视觉坐标点击在密集表格/下拉菜单中易点偏 `4~8px`） | **`74.2%`**（开源 VLM 直接回归 `1920×1080` 绝对像素坐标 `[x,y]` 误差大，12 步连乘后成功率崩塌） | **`95.6%`（提升 `+21.4 pts`！`82%` 步骤走确定性 DOM `element_id` 点击，剩余 `18%` Canvas/Citrix 步骤走 `Set-of-Marks [1]..[N]` 离散编号选择）** |
| **单步动作延迟 & 12 步端到端耗时** | `1,850 ms/步`（`22.2 秒/任务`，跨公有云传全屏 PNG 截图 RTT 高） | **`2,400 ms/步`（`28.8 秒/任务`）**（每步编码 `3,600` 个视觉 Tokens 极度沉重） | **加权 `625 ms/步`（`7.5 秒/任务`，提速 `3.84×`！A11y 快路径仅 `320ms/步`）** |
| **单条 12 步任务消耗 Tokens** | `48,000` 视觉与历史 Tokens/任务 | **`43,200` 视觉 Tokens/任务**（12 步 × `3,600` 全屏 Tile Tokens） | **`10,440` Tokens/任务（削减 `-75.8%`，A11y 树仅 `680` 文本词/步）** |
| **GPU 硬件规模与 3 年总 TCO** | `0` 自建卡 · 3 年浏览器时长费 + API 账单 **`$684.0万`**（且内网 ERP Cookie 出境） | **`64× H200` + `32` 台 CPU 浏览器节点** · 3 年总 TCO **`$561.6万`** | **`4× L40S + 16× H200`（`H200` 暴降 `-75.0%`）+ `32` 台 CPU 容器池 · 3 年总 TCO `$160.8万`（净省 `$523.2万 / -76.5%`）** |

> **架构师一句话定乾坤**：在企业级“新一代 AI RPA / Computer-Use 浏览器与桌面智能体”建设中，**“每一步都截一张 `1920×1080` 全屏大图丢给多模态大模型猜 `(x, y)` 像素坐标”是典型的算力与准确率双输陷阱**——单步 `3,600` 个视觉 Tokens 不仅让 `150 步/秒` 的集群吃掉 **`64× H200`**，而且大模型对密集财务表格细小复选框的像素坐标回归哪怕偏离 `6` 个像素就会点错行，12 步串下来任务成功率跌至 **`74.2%`**！生产级黄金架构必须遵循 **“结构化 DOM 优先、视觉标号兜底（A11y-First, Set-of-Marks Fallback）”** 原则：① **`82%` 标准 Web 交互走裁剪无障碍树（Pruned Accessibility Tree）**：通过 Playwright CDP 仅提取当前视口可交互节点并注入唯一数字编号（如 `[42] <button "提交申报">`，仅 **`680` 个纯文本 Tokens**），交由 **`8× H200`（`Qwen2.5-32B-FP8`）** 在 **`320ms`** 内直接输出 `click_id(42)`，点击准确率高达 **`98.4%`**；② **仅当遇到 `18%` Canvas 报表、Citrix 虚拟桌面、Flash/Applet 遗留系统或验证码时**，才触发 **`4× L40S`（运行 `OmniParser-v2` 图标/控件检测，耗时 `18ms`）** 在截图上叠加高对比度数字标签 **`[1]..[N]`（Set-of-Marks, SoM）**，再送入 **`8× H200`（`Qwen2.5-VL-72B-FP8`）** 将“连续像素坐标猜测”转化为“离散标签分类（`click_tag(14)`）”，将 12 步端到端成功率推升至 **`95.6%`**，H200 规模从 `64` 张压至 **`16` 张（`-75.0%`）**，3 年净省 **`$523.2万`（`-76.5%`）**！

---

## 2. 真实业务场景与痛点剖析（为什么传统 RPA 脚本易碎，而纯视觉 CUA 又太慢太贵？）

### 2.1 某大型银行运营中心与跨国物流集团“AI 替代传统 RPA”底座案例
- **业务规模**：全集团财务对账、报关单录入、跨 30 家外部税务/社保/船公司门户网站自动填报与内网旧版 SAP GUI 操作，常驻 **`2,000` 个并发无头浏览器/虚拟桌面会话（峰值 `150 动作步/秒`，每个业务单据平均需连续执行 `12` 个点击/输入/翻页动作）**。
- **三大生产级痛点**：
  1. **传统规则 RPA（UiPath / 固定 XPath 脚本）维护成本崩溃**：外部船公司或报税网只要前端微调一次 CSS 类名或弹窗位置，固定 XPath 脚本即刻全线报错，30 名 RPA 工程师每天疲于修脚本。
  2. **纯视觉 Computer-Use 模型“像素失明”与算力爆炸**：若全量采用“全屏截图 ➔ VLM 输出 `(x, y)`”，假定单步点击成功率为 `97.5%`，连续 12 步无差错的理论上限仅为 $0.975^{12} = 73.8\%$（实测 `74.2%`），且每步 `3,600` 视觉词导致单步耗时 `2.4 秒`。
  3. **商业 Browser Cloud 的内网穿透与合规死局**：企业核心财务 ERP、网银 U 盾网关与内部 OA 均部署在高安全隔离内网，绝不可能把内网登录态 Session Cookie 托管到外部公有云浏览器 SaaS。

---

## 3. 端到端双轨 GUI Agent 架构与三道水位线容量手算（SA Sizer）

```mermaid
flowchart LR
    subgraph Sandbox["1. K8s 轻量浏览器/桌面沙箱池 (32× CPU 节点 · 2,000 并发会话)"]
        S["Playwright / Chromium 容器池<br/>+ Wayland 轻量虚拟桌面<br/>峰值 150 动作步/秒"] --> D{"DOM / A11y 可达性判定器<br/>当前焦点是否为标准 HTML 控件?"}
    end

    subgraph FastPath["2. 82% 快路径：裁剪无障碍树 + 32B 文本推理 (8× H200 · 320ms)"]
        D -->|"82% 标准网页步骤 (123 步/秒)<br/>仅提取可见交互节点 (~680 Text Tok)"| A11Y["Pruned A11y Tree 序列化<br/>[12] input '纳税人识别号'<br/>[42] button '确认申报'"]
        A11Y --> LLM["Qwen2.5-32B-FP8 执行池 (8× H200)<br/>直接输出确定性指令: fill(12, '...') / click(42)<br/>单步准确率 98.4% · 零视觉编码开销"]
    end

    subgraph VisualPath["3. 18% 视觉兜底：4×L40S OmniParser 标号 + 8×H200 VLM"]
        D -->|"18% Canvas/Citrix/旧ERP/弹窗 (27 步/秒)"| OM["4× L40S: OmniParser-v2 (18ms)<br/>YOLO 控件检测 + 叠加 [1]..[N] 数字锚点 (SoM)"]
        OM --> VLM["8× H200: Qwen2.5-VL-72B-FP8<br/>基于 SoM 编号选择 click_tag(14)<br/>消除像素偏移 · 12步总成功率 95.6%"]
    end
```

### 3.1 12 步连乘成功率与 GPU/CPU 容器池容量手算公式
1. **为什么 `A11y-Tree + Set-of-Marks (SoM)` 能把 12 步任务成功率从 `74.2%` 拉升至 `95.6%`？**
   - 在 12 步复合任务中，设每步独立动作准确率为 $p_{\text{step}}$，配套单步失败后的 DOM 状态局部自检重试恢复率 $r_{\text{recover}} = 0.75$：
   - **纯视觉裸猜坐标（$p_{\text{raw}} = 0.915$）**：在密集 ERP 表格中极易点串行，即便允许重试，12 步端到端成功率仅为 **`74.2%`**。
   - **双轨混合架构（`82%` A11y 树 $p_{\text{a11y}} = 0.992$ + `18%` SoM 视觉标签 $p_{\text{som}} = 0.978$）**：加权单步首次命中率高达 **`98.95%`**，配合单步 DOM 变更校验（若点击后 500ms 内 DOM 树与网络请求无响应，自动切换至 SoM 视觉路径重试），12 步端到端一次结案率跃升至 **`95.6%`（`+21.4 pts`）**！
2. **GPU 与浏览器沙箱集群精确算卡（峰值 `150 步/秒`）**：
   - **快路径（`82%` = `123 步/秒` · 每步 `680` 输入词 + `60` 输出词 · `Qwen2.5-32B-FP8`）**：
     单张 `H200` 可稳态处理 `19.5 步/秒`。考虑安全水位 $\rho = 0.80$：
     $$N_{\text{H200,A11y}} = \left\lceil \frac{123}{19.5 \times 0.80} \right\rceil = \mathbf{8\times\text{H200}}$$
   - **视觉兜底路径（`18%` = `27 步/秒`）**：
     - **`OmniParser-v2` 视觉标号卸载池**：单张 `L40S` 每秒可处理 `85` 张截图的 YOLO 图标检测与 OCR 框叠加（`18ms/张`），仅需 **`4× L40S`**（含高可用冗余）；
     - **`Qwen2.5-VL-72B-FP8` 视觉决策池**：单张 `H200` 处理 `4.3 步/秒`，`27 步/秒` 在 $\rho = 0.80$ 下恰好需要 **`8× H200`**。
   - **K8s 无头浏览器沙箱池（`2,000` 并发会话）**：
     通过禁用 Chromium GPU 光栅化、启用共享只读根文件系统与 `zram` 压缩，单个轻量浏览器 Context 仅占 `380 MB` 内存与 `0.25 vCPU`；仅需 **`32` 台标准双路 CPU 节点（每台 `64 vCPU / 256GB RAM`，3 年总成本仅 `$28.2万`）** 即可承载全部 `2,000` 并发会话！

---

## 4. 四大 GUI / 浏览器智能体方案横向选型决策矩阵

| 架构方案 | 控件定位机制 | 12 步任务成功率 | 单步平均延迟 | `150 步/秒` GPU 配置 | 3 年总 TCO (含浏览器池) | 适用边界与选型建议 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 传统规则 RPA (`UiPath / 固定 XPath`)** | 硬编码 DOM XPath / 固定坐标 | 页面未改版时 `99%`；微改版即 **`0%` 崩溃** | `150 ms` | `0` GPU (纯人工写规则) | 维护人力极高 | 仅适合十年不改版的固定内部老系统固定表单 |
| **2. 商业 Browser Cloud + 公有云 CUA API** | 云端全屏截图视觉回归 | `84.5%` | `1,850 ms` | 云端托管 | **`$684.0万`** | 仅适合外部公开网页采集；**内网 ERP/网银严禁使用** |
| **3. 自建全屏截图纯 VLM 循环 (`64× H200`)** | 每步 `1080p` 截图直接猜 `(x,y)` | **`74.2%`** | `2,400 ms` | `64× H200` | `$561.6万` | 算力消耗大且密集表格点击易偏离，不推荐全量使用 |
| **4. `82%` A11y-Tree + `18%` `OmniParser SoM` + K8s 沙箱（推荐）** | **DOM 唯一 ID 优先 + 视觉数字锚点 `[1]..[N]` 兜底** | **`95.6%` (`+21.4pt`)** | **`625 ms` (`3.8×`)** | **`4× L40S + 16× H200` (`-75%`)** | **`$160.8万` (`-76.5%`)** | **企业级大规模 AI RPA 替代与跨系统自动化生产标准** |

---

## 5. 灵魂拷问 Q&A（Solution Architect 架构评审高频必考）

### Q1：为什么不能直接把网页的原始 `HTML` 源码塞给大模型，而要提取“裁剪后的无障碍树（Pruned Accessibility Tree）”？
- **答**：现代企业前端框架（React / Vue / Angular / SAP Fiori）生成的原始 HTML 充斥着大量嵌套 `<div>`、内联 SVG 路径与混淆 CSS 类名——**一个普通 ERP 订单页面的原始 HTML 动辄高达 `45,000 ~ 80,000` Tokens**，其中 `98%` 是不可交互的排版噪音！通过 Chrome DevTools Protocol (`Accessibility.getFullAXTree`) 结合视口可见性裁剪（Viewport Pruning），只保留具备交互角色（`button`, `textbox`, `combobox`, `link`, `checkbox`, `row`）且 `boundingBox.width > 0` 的活跃节点，可将页面表征从 `60,000` Tokens 压缩 **`98.8%` 至 `680` Tokens**，既省了 `90%` 算力，又彻底消除了噪音干扰！

### Q2：当 GUI Agent 操作涉及“点击确认打款”或“提交税务申报”等高风险不可逆动作时，架构上如何防止误操作？
- **答**：必须实施 **“动作风险分级与状态快照确认（Action Risk Gating & Pre-Commit Snapshot）”**：
  1. 在动作执行器（Executor）内置高危动词与选择器黑名单（凡按钮文本或 API 路径含 `提交/支付/删除/转账/Approve/Delete/Pay`），即使模型输出 `click(42)`，执行器也自动挂起会话；
  2. 立即截取包含目标按钮高亮红框的局部截图与表单摘要，通过企业微信/Teams/飞书卡片推送给业务经办人，经人工一键点击“确认授权”后才在同一个持久化浏览器 Context 中放行该次点击！

---

## 6. 生产落地核对清单（Pre-Production Architecture Checklist）

- [ ] **DOM A11y 树深度裁剪**：过滤所有 `aria-hidden="true"`、零尺寸元素与纯装饰性容器，为每个可交互元素动态注入 `data-agent-id="1..N"` 属性。
- [ ] **动作后状态差分校验（Post-Action DOM/Network Diff）**：每次 `click / fill` 后等待 `300ms` 检查 DOM Mutation 或 XHR 网络活动；若页面无任何反应（如被透明遮罩挡住），立即自动降级触发 `L40S OmniParser SoM + H200 VLM` 视觉路径。
- [ ] **浏览器容器轻量化与内存防泄漏**：为 Chromium 容器挂载 `--disable-dev-shm-usage=false`（分配 `2GB /dev/shm` tmpfs），每完成 50 个单据自动优雅回收重建 Context，杜绝长周期内存泄漏。
