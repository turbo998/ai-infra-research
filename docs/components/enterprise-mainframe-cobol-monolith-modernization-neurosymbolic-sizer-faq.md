# 企业核心主机与遗留单体系统现代化重构（`COBOL / PL/I / Java EE → 云原生 Java 21 / Go`）选型（`IBM watsonx Code Assistant for Z` vs `AWS Mainframe Modernization` vs `神经符号 AST/PDG 切片 + 16×H200 + 黄金主数据影子回放工厂`）精算指南

> **关联导航**：[English Version](./enterprise-mainframe-cobol-monolith-modernization-neurosymbolic-sizer-faq.en.md) · [H5 交互精学页](../h5/mainframe-cobol-monolith-modernization-neurosymbolic-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-mainframe-cobol-monolith-modernization-neurosymbolic-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-mainframe-cobol-monolith-modernization-neurosymbolic-sizer-cards.html) · [可复现实验](../../experiments/enterprise_mainframe_cobol_monolith_modernization_neurosymbolic_sizer/run.py)

![Enterprise Mainframe COBOL Modernization Selection Summary](../../assets/svg/enterprise-mainframe-cobol-monolith-modernization-neurosymbolic-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | 商业主机转换套件 + 原厂咨询（`IBM watsonx Code Assistant for Z`） | AWS Mainframe Modernization + Amazon Q Transform | 纯大模型逐行直译（无 PDG 切片与影子对账，反模式） | **神经符号重构工厂（`ANTLR PDG` 切片 + `16×H200` + `BigDecimal` 定点校验 + 黄金批跑对账）** |
| :--- | :--- | :--- | :--- | :--- |
| **3 年总 TCO（`1,500 万行 COBOL / CICS / JCL / DB2`）** | `$11.40M` | `$8.85M` | `$6.20M`（返工成本失控） | **`$2.76M`（节省 `$8.64M` / `-75.8%`）** |
| **1,500 万行核心系统整体迁移交付周期（原人工 `36 个月`）** | `18.0 个月` | `15.5 个月` | `24.0 个月`（测试卡死） | **`9.5 个月`（提速 `3.79×`）** |
| **生产批处理与联机交易逐位等价通过率（Bit-Exact Pass）** | `91.5%` | `89.2%` | `61.5%` | **`99.4%`（自动生成 Golden-Master 对账单测）** |
| **`COMP-3` 压缩十进制财务定点舍入漂移率（`±$0.01` 错账）** | `0.8%` | `1.2%` | `6.4%`（误用 `double/float`） | **`0.0%`（AST 强制映射 `BigDecimal` + 舍入模式锁死）** |
| **核心银行账务源码与交易数据主权** | 厂商云 / 专有设备 | AWS 云区域 | 公有云 API | **`100%` 银行核心研发内网闭环** |

**一句话架构师裁决**：
在迁移银行、保险与政务核心系统的 `1,500 万行` 遗留 `COBOL / CICS / JCL` 代码时，**绝对禁止把上万行包含 `PERFORM THRU`、`GO TO` 和 `COPYBOOK` 全局共享内存的 COBOL 源码直接塞进通用大模型逐行硬翻**（不仅上下文断裂，还会把 `PIC S9(9)V99 COMP-3` 压缩十进制误译为 IEEE 754 `double` 浮点数，引发 `6.4%` 的一分钱计息错账！）。最佳企业生产架构是 **“四阶神经符号重构流水线（Neuro-Symbolic Modernization Factory）”**：
1. **Stage 1（`ANTLR / Tree-sitter` 静态程序依赖图 `PDG` 切片）**：先用确定性编译器前端解析全部 `COPYBOOK` 数据字典、控制流图（CFG）与数据流边界，将巨型批处理作业切分为高内聚的独立业务事务子图；
2. **Stage 2（`16× H200` 规格提取与双阶段转译）**：先由 `DeepSeek-R1-70B` 提取业务规则规约（Business Spec），再由 `Qwen2.5-Coder-32B` 生成云原生 `Java 21 / Spring Batch` 代码；
3. **Stage 3（`COMP-3` 定点算术 AST 静态门禁）**：强制拦截一切 `float/double` 金额类型，统一重写为显式指定 `MathContext` 与截断规则的 `BigDecimal`（`0.0%` 舍入漂移）；
4. **Stage 4（Golden-Master 生产流量影子回放对账）**：将主机历史 JCL 输入带与 CICS 报文同时回放至旧主机与新容器，自动对未对齐的 `0.6%` 边界用例执行反例驱动修复（CEGAR），将 `1,500 万行` 迁移周期从 `36 个月` 压缩至 **`9.5 个月`（快 `3.79×`）**，3 年净省 **`$8.64M`（`-75.8%`）**。

---

## 二、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["1,500 万行遗留代码<br/>COBOL / CICS / JCL / DB2 Copybooks"] --> B["Stage 1: ANTLR 编译器前端 + PDG 图切片<br/>解析全局 Copybook 内存布局与调用链"]
    B --> C["Stage 2: 16× H200 神经符号转译池<br/>R1-70B 提炼业务规约 → Qwen2.5-Coder 生成 Java 21"]
    C --> D["Stage 3: COMP-3 定点算术 AST 静态门禁<br/>禁绝 float/double · 100% 锁死 BigDecimal 精度"]
    D --> E["Stage 4: Golden-Master 影子流量对账台<br/>对比主机 EBCDIC 批跑输出 · 自动反例修复 (99.4% 等价)"]
```

---

## 三、 生产落地 Checklist
- [ ] **先提炼业务规约再写新代码（Spec-First Transpilation）**：切勿把 COBOL 的面条式控制流一比一照搬成“长得像 Java 的 COBOL（Jobol）”。
- [ ] **EBCDIC 与 ASCII 排序序（Collating Sequence）显式转换**：在 COBOL 中数字字符排在字母之后（EBCDIC），而在 UTF-8/ASCII 中数字排在字母之前，所有依赖 `SORT` 或范围比较的逻辑必须挂载显式 Comparator。
