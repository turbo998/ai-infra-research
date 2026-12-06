# 企业级持续数据飞轮（Data Flywheel）、生产难例挖掘与合成数据蒸馏（`671B → 14B/8B`）架构及 TCO 精算指南（#818）

> **核心结论（3 分钟速读版）**：企业在将垂直业务场景（理赔审核、合规审查、工单分派、领域代码/SQL 生成）投入生产后，如果**永远把 `100%` 的生产流量全量打给千亿级旗舰大模型（如 `DeepSeek-V3/R1 671B` 或 `405B`）**，不仅需要常驻 **`112× H200`（3 年 TCO `$8.92M`，ITL `14.8ms`）**，而且纯靠堆砌 Few-Shot Prompt 很快会撞上 **`93.2%` 的领域准确率天花板**；反之，若把未经过滤的生产日志直接灌给小模型微调，则会引发严重的**模型坍塌（准确率暴跌 `-11.4 pts` 至 `81.8%`）与客户 PII 权重记忆泄漏**。通过构建 **四阶闭环企业数据飞轮（Closed-Loop Production Data Flywheel）**：① **`3.5%` 高价值边界难例挖掘 + PII 脱敏门禁**（仅采集用户手动修改、工具报错重试、置信度摇摆样本，经 `MinHash` 去重与 `Presidio` 脱敏实现 `0.0%` PII 入库）；② **零边际成本夜间潮汐算力 `R1` Teacher `Best-of-8` 拒绝采样（Execution-Verified Rejection Sampling）**（复用 `00:00–06:00` 闲置推理卡生成 8 条推理轨迹，仅保留通过编译器/规则引擎/PRM 校验的 `100%` 正确对，单样本成本从人工标注 `$18.50` 降至 **`$0.012`**，`-99.93%`）；③ **`70%` 新增难例 + `30%` 历史回放池（Replay Buffer）的周级 `SFT + DPO/SimPO` 蒸馏至 `14B FP8` 领域专精模型**；④ **置信度级联路由（`84.0%` 常规与中度复杂流量由 `14B FP8` 承接，仅 `16.0%` 未知长尾回退 `671B` Teacher）**，可将业务端到端准确率反超通用千亿模型至 **`94.6%`（`+1.4 pts`）**，主力生成延迟从 `14.8ms` 降至 **`3.8ms`（提速 `3.89×`）**，并将总 GPU 集群从 `112× H200` 缩减至 **`28× H200`（`10×` 跑 `14B` + `18×` 跑 `671B`，`-75.0%`）**，3 年累计净省 **`$6.12M`**。

![企业级持续数据飞轮、生产难例挖掘与 671B→14B 合成蒸馏架构图](../../assets/svg/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer-faq-summary.svg)

---

## 一、核心结论卡片（Architect's Quick-Glance Summary）

| 评估维度 | ⛔ 100% 流量永久调用 671B 旗舰模型（Baseline） | ⚠️ 全量原始日志盲目微调 14B（Naive Log SFT） | ✅ 3.5% 难例挖掘 + 夜间 R1 验证蒸馏 + 84/16 路由（Target） | 架构收益与工程边界 |
| :--- | :--- | :--- | :--- | :--- |
| **生产流量承接结构** | `100%` 走 `671B FP8`（杀鸡全用宰牛刀） | `100%` 强行切至未校准 `14B` | **`84.0%` 走蒸馏后 `14B FP8` + `16.0%` 长尾走 `671B`** | 兼顾领域极致吞吐与开放长尾兜底 |
| **垂直业务端到端准确率** | `93.2%`（受限于静态 Prompt 上下文长度） | `81.8%`（幻觉自激放大 `-11.4 pts`） | **`94.6%`（反超纯 671B `+1.4 pts`）** | 领域规则内化进权重 + 长尾回退双保险 |
| **生成延迟（TPOT / ITL）** | `14.8 ms/tok` | `3.8 ms/tok` | **加权均值 `5.56 ms/tok`（主力 84% 流量仅 `3.8 ms/tok`）** | **主力交互速度提升 `3.89×`** |
| **训练数据构建单价与周期** | 人工专家标注 `$18.50/条`（季度级 9 周滞后） | `$0` 但含大量垃圾重复与错误标签 | **夜间闲置卡合成验证 `$0.012/条`（周级 `4.2h` 自动迭代）** | **数据获取成本降低 `-99.93%`**，周级敏捷进化 |
| **PII 隐私记忆与灾难遗忘** | 无微调，但推理 Prompt 极长 | ⛔ 实名 PII 被记入权重 + 严重遗忘旧能力 | **✅ `Presidio` 100% 脱敏 + `30%` Replay Buffer 防遗忘** | **`0.0%` PII 权重泄漏**，历史基准零退化 |
| **集群规模与 3 年总 TCO** | **`112× H200`**（3 年 TCO **`$8.92M`**） | `14× H200`（因准确率崩盘无法上线） | **`28× H200`（`10× 14B` + `18× 671B`，3 年 TCO `$2.80M`）** | **3 年净省 `$6.12M`（`-75.0%` GPU 卡数）** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型必答）

### Q1：为什么很多企业尝试把线上大模型的问答日志导出来直接微调 `8B/14B` 小模型，结果越训越傻（Model Collapse），甚至在客服对话里背诵出其他客户的手机号？
* **三大致命陷阱**：
  1. **96.5% 的线上流量是低信息熵重复样本**：把每天几百万条同质化的简单问答全量喂给 SFT，会导致模型在高频句式上严重过拟合（Overfitting），丧失泛化推理能力；
  2. **把大模型自身的幻觉（Hallucination）当成 Ground Truth 训练**：线上日志里未加校验的模型输出包含 `5%~8%` 的隐蔽事实或逻辑错误，直接拿来蒸馏会让小模型忠实学会并放大这些错误（准确率暴跌 `-11.4 pts`）；
  3. **实名 PII 永久刻入模型权重**：未脱敏日志中的客户姓名、身份证号、内部密钥一旦进入梯度更新，会被模型记忆并在跨租户回答中意外吐出。
* **正确工程范式（3.5% 高价值难例网关捕获 + 强制 PII 擦除）**：
  - 在 AI Gateway 异步旁路（Copy-on-Write）仅捕获 **4 类高信息量黄金触发器（仅占总流量 `3.5%`）**：① 用户在 UI 上手动编辑/修正了 AI 的输出（Implicit DPO Chosen/Rejected 对）；② Agent 工具调用/SQL 执行第一次报错、第二次重试才成功；③ 路由分类器置信度处于 `[0.45, 0.70]` 摇摆区间；④ 用户点击点踩（Thumbs-Down）。
  - 所有入选样本必须先过 **`Presidio + 正则 + 语义近似去重（MinHash LSH，阈值 0.85）`**，将真实 PII 替换为符合语法分布的合成假名，确保 **`0.0%` 生产隐私进入训练集**。

### Q2：请业务专家（医生、律师、资深架构师）手写微调数据每条成本高达 `$18.50` 且需要几个月，如何利用夜间闲置 GPU 实现 `$0.012/条` 的高纯度合成数据蒸馏？
* **核心机制：Execution-Verified Rejection Sampling（执行验证拒绝采样 + DPO 正负对合成）**：
  1. **零硬件新增（复用 `00:00–06:00` 夜间潮汐闲置推理卡）**：白天服务在线流量的 GPU 在深夜有 `75%` 处于空闲（参见 `#793 / #814`）。夜间自动拉起批处理蒸馏流水线，用满血 **`DeepSeek-R1 671B`** 针对白天捕获的难例 Prompt 以温度 $T=0.7$ 采样 **$N=8$ 条候选思维链与回答**；
  2. **确定性验证器（Deterministic Verifier）过滤掉所有错误轨迹**：
     - 对代码/SQL/JSON 类任务：直接在沙箱中运行 AST 解析、`EXPLAIN` 或单元测试；
     - 对业务规则/合规审查类任务：运行确定性 Python 规则断言 + 独立 `70B Reward Model` 交叉打分；
  3. **自动构造 SFT + DPO 三元组 $(x, y_{\text{win}}, y_{\text{lose}})$**：将通过全部验证的最优简洁回答作为 $y_{\text{win}}$（用于 SFT 及 DPO 正样本），将被验证器拦截的原 `14B` 错误输出作为 $y_{\text{lose}}$（用于 DPO/SimPO 负样本），让 `14B` 学生模型精准消除特定边界错误！

### Q3：每周自动蒸馏更新 `14B` 模型时，如何防止“修好了新 Bug，却忘了老本领”（Catastrophic Forgetting），又如何保证上线绝对安全？
* **防遗忘黄金配比（`70%` 当周难例 + `30%` 锚定回放池 Replay Buffer）**：每次 LoRA / 全参增量训练时，严格混入 `30%` 覆盖全业务核心基准的 **Golden Replay Dataset**，并加 KL 散度正则项约束，确保通用指令遵循能力零退化。
* **三级自动化灰度发布门禁（Zero-Regression Shadow Pipeline）**：
  1. **离线黄金评测集门禁（1,200 题 Golden Eval）**：新模型准确率必须严格高于上周版本且在安全红队集上 `0` 违规；
  2. **线上 5% 影子流量比对（Shadow Mirroring，不返回给用户）**：网关将 `5%` 线上流量异步复制给新版本 `14B-vNext`，实时比对输出一致性与延迟；
  3. **从 `5% → 25% → 84%` 渐进放量**：全程耗时仅 **`4.2` 小时**，若线上工具报错率上升 `>0.2%` 则在 `3` 秒内一键切回上一版 LoRA 权重。

---

## 三、数据飞轮架构流向与容量手算公式（Architecture & Capacity Math）

```mermaid
flowchart LR
    REQ["🌐 生产业务流量 (500 QPS)<br/>理赔 / 合规 / 工单 / SQL"] --> ROUTER["🧭 置信度级联路由器<br/>(2.2ms 复杂度与领域判定)"]

    ROUTER -->|84.0% 领域已覆盖流量| SLM["⚡ 14B FP8 领域蒸馏专精池<br/>(10× H200 · ITL 3.8ms · 准确率 95.1%)"]
    ROUTER -->|16.0% 未知新题 / 极高复杂度| LLM["🧠 671B FP8 旗舰兜底池<br/>(18× H200 · ITL 14.8ms · 准确率 92.0%)"]

    SLM -.->|异步捕获 3.5% 难例:<br/>用户修改 / 工具重试 / 低置信度| MINE["🔍 Stage 1: 难例挖掘与脱敏<br/>MinHash 去重 + Presidio PII 擦除"]
    LLM -.->|异步捕获长尾新题| MINE

    MINE --> SYNTH["🌙 Stage 2: 夜间潮汐 R1 Best-of-8<br/>00:00-06:00 复用闲置卡 ($0 新增)<br/>沙箱/规则引擎确定性验证过滤"]
    SYNTH --> TRAIN["🏋️ Stage 3: 周级 SFT + DPO 蒸馏<br/>70% 新增难例 + 30% Replay 防遗忘<br/>4.2h 训完 + 5% Shadow 灰度上线"]
    TRAIN -->|每周热更新权重| SLM
```

### 核心手算公式（飞轮蒸馏后的双层集群容量精算）
设企业核心垂直业务峰值吞吐需求为 $Q_{\text{total}} = 500\text{ req/s}$（平均输入 `2,400` tok，输出 `350` tok）：
1. **无数据飞轮（100% 流量长期跑在 `671B FP8` 旗舰模型）**：
   - 单张 H200 在 `671B` 上有效承载约 `4.46 req/s` $\implies \lceil 500 / 4.46 \rceil = \mathbf{112\times\text{H200}}$（3 年 TCO **`$8.92M`**）。
2. **闭环数据飞轮稳定态（`84.0%` 流量由蒸馏后 `14B FP8` 承接，`16.0%` 长尾走 `671B FP8`）**：
   - **`14B FP8` 专精池**（承接 $500 \times 84\% = 420\text{ req/s}$，单张 H200 可高并发承载 `42.0 req/s`）：
     $$\text{GPU}_{14\text{B}} = \left\lceil \frac{420}{42.0} \right\rceil = \mathbf{10\times\text{H200}}$$
   - **`671B FP8` 兜底与难例导师池**（承接 $500 \times 16\% = 80\text{ req/s}$）：
     $$\text{GPU}_{671\text{B}} = \left\lceil \frac{80}{4.46} \right\rceil = \mathbf{18\times\text{H200}}$$
   - **飞轮总计**：$10 + 18 = \mathbf{28\times\text{H200}}$（夜间 `00:00–06:00` 直接复用这 `28` 张卡跑 `Best-of-8` 合成与微调，**零额外训练卡采购**），总卡数削减 **`-75.0%`（净省 `84` 张 H200 = `-$6.12M`）**！

---

## 四、多方案横向选型决策矩阵（Architecture Comparison Matrix）

| 选型方案 | 垂直领域准确率 | 主力请求 ITL 延迟 | 单条训练样本构建成本 | 知识迭代周期 | 生产 GPU 集群规模 | 3 年总拥有成本（TCO） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 A：100% 流量永久调用 671B 旗舰** | `93.2%` | `14.8 ms` | N/A（仅改 Prompt） | Prompt 越写越长且易冲突 | `112× H200` | `$8.92M` |
| **方案 B：人工专家标注 + 季度微调 14B** | `93.8%` | `3.8 ms` | `$18.50 / 条`（极贵） | `9 周`（严重滞后业务） | `36× H200` | `$6.38M`（含 `$3.7M` 人工标注费） |
| **方案 C：全量未过滤生产日志直接 SFT** | `81.8%`（坍塌） | `3.8 ms` | `$0.002 / 条` | 随时（但越训越差） | `14× H200` | ⛔ 准确率与 PII 违规无法投产 |
| **方案 D：3.5% 难例挖掘 + 夜间 R1 验证蒸馏 + 84/16 级联（推荐）** | **`94.6%`（`+1.4 pts`）** | **`3.8 ms`（快 `3.89×`）** | **`$0.012 / 条`（`-99.93%`）** | **每周自动进化（`4.2h`）** | **`28× H200`（`-75.0%`）** | **`$2.80M`（3 年净省 `$6.12M`）** |

---

## 五、生产落地 Checklist（Solution Architect Go-Live Checklist）

- [ ] **严禁将未验证的模型输出直接回灌训练**：所有 Teacher 合成轨迹必须经过 **代码编译器 / SQL 执行器 / 确定性业务规则断言 + 独立 PRM** 双重校验后才允许入库。
- [ ] **把用户的 UI 修改行为（User Edit Diff）转化为天然 DPO 偏好对**：将模型原始生成记为 $y_{\text{rejected}}$、用户最终提交文本记为 $y_{\text{chosen}}$，这是零标注成本、含金量最高的对齐信号。
- [ ] **每次周级微调强制混入 `30%` 历史 Golden Replay Buffer**：防止模型在修复本周新业务规则时遗忘上个月的基础格式与安全边界。
- [ ] **复用夜间潮汐闲置推理卡执行离线合成与训练**：通过 Kubernetes Kueue 在 `00:00–06:00` 自动挂载合成采样与 LoRA/DPO 任务，白天 `07:00` 前释放全部显存回归在线服务。

---

## 六、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **交互式 H5 精读实验室**：[企业级数据飞轮、难例挖掘与 671B→14B 合成蒸馏工作台（`docs/h5/data-flywheel-synthetic-distillation-slm-lab.html`）](../h5/data-flywheel-synthetic-distillation-slm-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[Data Flywheel & Synthetic Distillation Sizer（`docs/reports/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer.html`）](../reports/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer-cards.html`）](../reports/enterprise-data-flywheel-synthetic-distillation-domain-slm-tco-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_data_flywheel_synthetic_distillation_domain_slm_tco_sizer/run.py`](../../experiments/enterprise_data_flywheel_synthetic_distillation_domain_slm_tco_sizer/run.py)
