# 企业级核心老旧系统重构（COBOL / 大型机 / Java 6 迁移工厂）：程序依赖图（PDG）拓扑切分、业务契约提取与差分等价验证容量精算指南（#824）

> **核心结论（3 分钟速读版）**：银行、保险、电信与制造业在将 **`1,500 万行（15M LOC）` 核心老旧代码（大型机 COBOL/CICS、存储过程 PL/SQL、Java 6 单体）** 现代化迁移至云原生 `Java 21 / Go / C#` 时，最惨痛的失败教训是**“把上万行的老代码直接塞进大模型 `128K` 窗口，下指令‘请翻译成 Java’”**——由于老代码充斥着跨文件共享内存（`COBOL Copybook / REDEFINES`）、`PERFORM THRU / GO TO` 跳转以及定点压缩十进制（`PIC S9(9)V99 COMP-3`），大模型不仅会静默漏掉 30% 的边界分支（功能等价通过率仅 **`38.0%`**），还会在 **`22.5%`** 的金融算式中把定点金额误译成二进制浮点 `double` 引发“一分钱截断差错”，陷入 15 轮盲目重试死循环并耗费 **`96× H200`（3 年算力 TCO `$6.91M`，工期拖延至 `30` 个月）**。通过构建 **四阶神经符号代码现代化迁移工厂（Neuro-Symbolic Code Modernization Factory）**：① **`ANTLR / Joern` 程序依赖图（PDG）自底向上拓扑切片**（将 `12,000` 行巨石程序按数据流/控制流解耦为 **`350` 行** 无环叶子单元，预先展开全部 `Copybook` 内存布局）；② **中间态业务契约提取 + 确定性类型映射编译器规则**（强制 `COMP-3 → BigDecimal` 与 `EBCDIC → ASCII` 排序规则转换，消除 `100%` 浮点与字符集隐患）；③ **GnuCOBOL/旧 JVM 与新服务双跑差分属性测试（Differential Property-Based Fuzzing：每个切片自动跑 `1,000` 组边界输入与生产录制流量比对，耗时 `1.2s`）**；④ **`88%` 切片由 `32B-Coder FP8` 一次合成通过，仅 `12%` 复杂状态机回退 `DeepSeek-R1`**，可将自动等价验证通过率从 `38.0%` 拉升至 **`96.8%`（`+58.8 pts`）**，总工期从 `30` 个月缩短至 **`7.5` 个月（提速 `4.0×`）**，GPU 集群从 `96× H200` 缩减至 **`24× H200`（`-75.0%`，纯算力净省 `$5.18M`，连同外包人工返工共省 `$19.85M`）**。

![企业级核心老旧系统重构（COBOL/Java 迁移工厂）、PDG 拓扑切分与差分等价验证架构图](../../assets/svg/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer-faq-summary.svg)

---

## 一、核心结论卡片（Architect's Quick-Glance Summary）

| 评估维度 | ⛔ 整文件生塞 128K 端到端直译（Naive Direct Translate） | ⚠️ 仅按物理行数硬切 + 生成普通单元测试 | ✅ PDG 拓扑切片 + 业务契约双阶段合成 + 双引擎差分 Fuzz 验证 + 88/12 路由（Target） | 架构收益与工程边界 |
| :--- | :--- | :--- | :--- | :--- |
| **代码分解与上下文组织** | 12,000 行整文件直塞（严重漏分支） | 按 500 行硬切（切断 `PERFORM` 与全局变量修改） | **`ANTLR/Joern` PDG 控制流/数据流切片（`350` 行纯函数化叶子单元，按拓扑逆序迁移）** | 100% 明确输入/输出状态变量集合 |
| **金融定点精度与字符集保真** | `22.5%` 发生 `float/double` 截断或排序反转 | `14.2%` 精度漂移 | **`0.0%` 漂移（AST 规则强锁 `PIC S9V99 → BigDecimal` + `EBCDIC` 比较器包装）** | **一分钱不差（Bit-Exact 账务对齐）** |
| **等价性验证手段** | 让同一个 LLM 自己写单测测自己（同源幻觉） | 人工抽查（极慢且漏边界） | **旧引擎（GnuCOBOL/JVM6）vs 新代码 `1,000` 组属性 Fuzz + 生产流量影子双跑比对** | 旧程序本身即为 Ground Truth Oracle |
| **功能等价一次通过率** | `38.0%`（大量隐蔽边界 Bug） | `58.5%` | **`96.8%`（`+58.8 pts` 自动化等价通过率）** | 仅剩 `3.2%` 架构师人工终审 |
| **15M LOC 迁移工期** | `30.0 个月` | `18.5 个月` | **`7.5 个月`（整体交付提速 `4.0×`）** | 支撑按季度分批灰度切流下线大型机 |
| **迁移工厂 GPU 规模与 TCO** | **`96× H200`**（算力 **`$6.91M`** + 返工 `$21.4M`） | `56× H200`（算力 `$4.03M`） | **`24× H200`（算力 `$1.73M`，净省 `$5.18M` 算力 + `$14.67M` 人力）** | **GPU 卡数削减 `-75.0%`** |

---

## 二、灵魂拷问 Q&A（Cloud & AI Solution Architect 选型必答）

### Q1：为什么直接让大模型“把这段 COBOL / 老 PL-SQL 翻译成 Java”，生成的 Java 代码看起来很漂亮，一跑月底银行批处理结息就会出现成千上万笔“差一分钱”或死循环？
* **三大老旧语言底层语义陷阱（LLM 直译必踩）**：
  1. **隐式十进制截断与打包格式（Packed Decimal `COMP-3`）**：COBOL 中 `PIC 9(5)V99` 运算默认遵循特定的十进制截断或 `ROUNDED` 规则，且无符号溢出时会自动按位截断高位；若大模型将其翻译为 Java `double` 或未指定 `MathContext` 的 `BigDecimal`，在百万笔复利累加后必出账务不平！
  2. **共享内存重定义（`REDEFINES` 与 `Copybook` 全局工作区）**：老代码中经常用 `01 WS-RECORD REDEFINES WS-RAW-BYTES` 把同一块 200 字节内存按不同结构解析（类似 C 语言 `union`），且子例程通过修改全局 `WORKING-STORAGE` 传参。脱离全局数据流图直接按行数切块翻译，生成的新代码根本不知道哪些全局变量被隐式修改了。
  3. **`EBCDIC` 与 `ASCII/UTF-8` 排序顺序相反**：在大型机 `EBCDIC` 编码中，**字母排在数字前面（`'A' < '0'`）**；而在 `ASCII/UTF-8` 中，**数字排在字母前面（`'0' < 'A'`）**！老代码里依赖 `IF ACCT-ID > "900000"` 或二分查找的逻辑，直译到现代 Linux/Java 后分支判断结果完全反转！

### Q2：为什么绝对不能“让翻译代码的同一个大模型自己写 JUnit 单元测试来验证自己翻译得对不对”？什么是“双引擎差分属性测试（Differential Property-Based Fuzzing）”？
* **自写自测的同源幻觉陷阱（Self-Validation Fallacy）**：如果大模型在翻译代码时误解了某条 `PERFORM VARYING` 的边界条件（例如少循环了最后一次），它在为这段 Java 代码生成 JUnit 单元测试时，会**按照同一个错误理解去构造期望返回值 `assertEquals`**——结果单元测试 100% 绿灯通过，上线即酿成生产事故！
* **唯一可信的真值源（Ground Truth Oracle）就是老代码本身在老编译器上的运行结果**：
  1. 对切分出的每一个 `350` 行独立程序切片，静态分析器提取其输入结构（Input Struct）与输出结构（Output Struct）；
  2. 测试生成器（`jqwik / Hypothesis`）结合生产历史录制样本，自动生成 **`1,000` 组包含极值、零值、负数、空串、越界日期的输入向量**；
  3. **双跑比对（Shadow Differential Execution，`1.2s`）**：在沙箱中同时用 `GnuCOBOL / 旧版 JVM` 跑原代码、用 `Java 21` 跑新生成代码，逐字段比对 1,000 组输出是否 **Bit-Exact 100% 一致**；一旦发现第 412 组输入在旧代码中输出 `104.25` 而在新代码中输出 `104.26`，立即将该反例（Counterexample）喂回模型精准修复！

### Q3：如何组织 `1,500 万行` 规模的工业级迁移流水线，把 GPU 需求从 `96× H200` 压到 `24× H200`（`-75.0%`）？
* **三步工业化流水线编排**：
  1. **静态编译器干脏活（`0` Token 消耗）**：先用确定性编译器工具链（`ANTLR / ProLeap COBOL Parser / Joern PDG`）完成死代码删除（通常老系统有 **`22%` 从未被调用的僵尸代码**，直接归档免翻译！）、`Copybook` 展开与叶子到根（Leaf-to-Root）拓扑排序；
  2. **先提炼业务规则契约（Intermediate Business Spec），再生成目标代码**：先将晦涩的 `GO TO` 意大利面条代码提炼为结构化前置/后置条件说明与状态转换表，彻底解耦老语言语法包袱，再合成整洁的现代面向对象/领域驱动代码；
  3. **`88/12` 双层模型路由 + 批量前缀排序**：`88%` 常规切片由高吞吐 **`Qwen2.5-Coder-32B FP8`（配合 `#822` 前缀排序批处理）** 一次生成并通过差分测试；仅 `12%` 在差分测试中出现反例的复杂金融核算切片升级至 **`DeepSeek-R1 671B`** 深度推理修复。

---

## 三、四阶老旧代码现代化迁移工厂数据流与容量手算公式（Architecture & Capacity Math）

```mermaid
flowchart LR
    LEGACY["🏛️ 1,500万行核心老系统<br/>COBOL / CICS / PL-SQL / Java 6"] --> PDG["🌳 Stage 1: Joern PDG 静态拓扑切片<br/>剔除 22% 僵尸死代码 (免翻译)<br/>切分为 350-LOC 叶子到根无环单元"]

    PDG --> SPEC["📜 Stage 2: 业务契约提取 + 确定性类型锁<br/>PIC S9V99 → BigDecimal 强约束<br/>EBCDIC 排序适配器自动注入"]

    SPEC --> GEN["⚡ Stage 3: 88/12 分层代码合成池 (24× H200)<br/>• 88% 切片: 32B-Coder FP8 高密批生成<br/>• 12% 复杂切片: DeepSeek-R1 深度修复"]

    GEN --> DIFF["⚖️ Stage 4: 双引擎差分 Fuzz 验证沙箱 (1.2s)<br/>GnuCOBOL/JVM6 vs Java 21<br/>1,000 组边界输入 + 生产录制流量逐位比对"]
    DIFF -->|发现字节级差异反例| GEN
    DIFF -->|100% Bit-Exact 通过| PROD["✅ 云原生微服务上线<br/>等价通过率 96.8% · 工期 30→7.5 个月"]
```

### 核心手算公式（迁移工厂吞吐与 GPU 规模推导）
设待迁移代码库总量为 $L_{\text{total}} = 15,000,000\text{ LOC}$：
1. **静态死代码裁剪 + PDG 拓扑切片**：
   - 静态调用图剔除 `22%` 不可达历史废弃代码后，有效迁移代码为 $11.7\text{M LOC}$，按平均 `350 LOC/切片` 拆分为 $N_{\text{slice}} = 33,428$ 个独立可验证单元。
2. **粗放整文件直译 + 15 轮盲目重试（Baseline）**：
   - 每次塞入数万 Token 上下文反复全量重写，平均每万行代码消耗 `18.4M` tokens，需 **`96× H200`** 跑满 `30` 个月（算力成本 **`$6.91M`**，且仅 `38.0%` 等价通过，外包人工修 Bug 耗资 `$21.40M`）。
3. **PDG 切片 + 88/12 路由 + 差分反例定向修复（Target）**：
   - `88%` 切片由 `32B-Coder FP8` 在 1.2 轮内一次通过差分验证，仅 `12%` 切片调用 `671B R1`（平均 2.1 轮反例修复），并结合 `#822` 异步批处理高密调度：
     $$\text{GPU}_{\text{Factory}} = \mathbf{14\times\text{H200 (32B-Coder)}} + \mathbf{10\times\text{H200 (671B-R1 Escalation)}} = \mathbf{24\times\text{H200}} \quad (-75.0\%\text{ GPUs})$$
   - 仅用 **`7.5` 个月** 完成全部 `15M LOC` 迁移，算力 TCO 降至 **`$1.73M`（纯算力净省 `$5.18M`，总项目成本净省 `$19.85M`）**！

---

## 四、多方案横向选型决策矩阵（Architecture Comparison Matrix）

| 选型方案 | 自动化功能等价通过率 | 金融定点精度差错率 | 15M LOC 交付工期 | 所需 GPU 集群规模 | 3 年 GPU 算力成本 | 含人工 QA/返工总项目成本 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 A：纯外包人工手写重写（Traditional SI）** | N/A（全靠人写） | `4.5%` | `36.0 个月` | `0` 卡 | `$0` | `$24.50M`（极慢且断代缺人） |
| **方案 B：128K 整文件塞入 LLM 直译** | `38.0%` | `22.5%`（`double` 截断） | `30.0 个月` | `96× H200` | `$6.91M` | `$28.31M`（含 `$21.4M` 人工返工） |
| **方案 C：物理行数切分 + LLM 自写 JUnit 单测** | `58.5%`（自测同源幻觉） | `14.2%` | `18.5 个月` | `56× H200` | `$4.03M` | `$16.80M` |
| **方案 D：PDG 拓扑切片 + 业务契约 + 双跑差分 Fuzz + 88/12 路由（推荐）** | **`96.8%`（`+58.8 pts`）** | **`0.0%`（AST 强锁 `BigDecimal`）** | **`7.5 个月`（快 `4.0×`）** | **`24× H200`（`-75.0%`）** | **`$1.73M`（省 `$5.18M`）** | **`$8.46M`（总成本净省 `$19.85M`）** |

---

## 五、生产落地 Checklist（Solution Architect Go-Live Checklist）

- [ ] **禁止直接翻译未经静态依赖分析的整文件老代码**：必须先用 `ANTLR / Joern` 构建程序依赖图（PDG），剔除 ~20% 死代码，并按叶子到根（Leaf-to-Root）拓扑顺序切分为 `<400` 行的独立单元。
- [ ] **在 AST 编译器层硬编码数值精度与字符集映射规则**：强制将 `COBOL PIC S9V99 COMP-3` 映射为指定精度与舍入模式的 `BigDecimal`，对涉及字符串比较的逻辑注入 `EBCDIC` 排序规则适配器。
- [ ] **严禁让 LLM 自己写单测验证自己**：必须搭建“旧编译器运行结果 vs 新代码运行结果”的 **双引擎差分属性测试沙箱（Differential Fuzzing + 生产录制流量重放）**。
- [ ] **采用“先提取业务规则契约（Spec），再合成现代代码”的两步法**：避免生成出“用 Java 语法写的面条式 COBOL（JOBOL）”。

---

## 六、配套交互式学习与精算工具（Interactive Lab & Sizers）

- 📱 **交互式 H5 精读实验室**：[企业级老旧代码现代化迁移工厂与差分验证工作台（`docs/h5/legacy-code-modernization-cobol-java-factory-lab.html`）](../h5/legacy-code-modernization-cobol-java-factory-lab.html)
- 🧮 **独立生产级 HTML 容量精算器**：[Legacy Code Modernization Factory Sizer（`docs/reports/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer.html`）](../reports/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer.html)
- 📊 **7-Card 4:5 架构测评简报**：[7-Card Visual Deck（`docs/reports/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer-cards.html`）](../reports/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer-cards.html)
- 🐍 **可复现 Python 精算模型**：[`experiments/enterprise_legacy_code_modernization_cobol_java_ast_verification_factory_sizer/run.py`](../../experiments/enterprise_legacy_code_modernization_cobol_java_ast_verification_factory_sizer/run.py)
