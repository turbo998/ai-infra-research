# Enterprise Legacy Mainframe & Monolith Modernization (`COBOL / PL/I / Java EE → Cloud-Native Java 21 / Go`) Selection (`IBM watsonx Code Assistant for Z` vs `AWS Mainframe Modernization` vs `Neuro-Symbolic AST/PDG + 16×H200 + Golden-Master Harness`)

> **Navigation**: [中文版](./enterprise-mainframe-cobol-monolith-modernization-neurosymbolic-sizer-faq.md) · [Interactive H5 Lab](../h5/mainframe-cobol-monolith-modernization-neurosymbolic-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-mainframe-cobol-monolith-modernization-neurosymbolic-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-mainframe-cobol-monolith-modernization-neurosymbolic-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_mainframe_cobol_monolith_modernization_neurosymbolic_sizer/run.py)

![Enterprise Mainframe COBOL Modernization Selection Summary](../../assets/svg/enterprise-mainframe-cobol-monolith-modernization-neurosymbolic-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (3-Minute Read)

| Dimension | Commercial Mainframe AI + SI (`IBM watsonx Code Assistant for Z`) | AWS Mainframe Modernization + Q Transform | Naive Line-by-Line LLM Translation (Anti-Pattern) | **Neuro-Symbolic Factory (`ANTLR PDG + 16×H200 + BigDecimal Gate + Golden-Master Replay`)** |
| :--- | :--- | :--- | :--- | :--- |
| **3-Year TCO (`15M LOC` `COBOL / CICS / JCL / DB2`)** | `$11.40M` | `$8.85M` | `$6.20M` (Massive rework) | **`$2.76M` (Saves `$8.64M` / `-75.8%`)** |
| **End-to-End `15M LOC` Migration Schedule (`36m` Manual)** | `18.0 months` | `15.5 months` | `24.0 months` (QA stall) | **`9.5 months` (`3.79×` faster)** |
| **Bit-Exact Batch & CICS Functional Equivalence** | `91.5%` | `89.2%` | `61.5%` | **`99.4%` (Automated CEGAR replay loop)** |
| **`COMP-3` Packed-Decimal Rounding Drift (`±$0.01`)** | `0.8%` | `1.2%` | `6.4%` (`float/double` bug) | **`0.0%` (AST-enforced `BigDecimal` scale)** |
| **Core Banking Source Code Sovereignty** | Vendor Cloud / Appliance | AWS Region | Public API | **`100%` Air-Gapped Banking Intranet** |

**Architect's Verdict**:
Never feed monolithic `COBOL` programs with global `COPYBOOK` memory layouts directly into an LLM for line-by-line translation (`61.5%` equivalence and `6.4%` `COMP-3` penny-rounding drift). Deploy a **4-Stage Neuro-Symbolic Modernization Factory**:
1. **Stage 1 (`ANTLR` Program Dependence Graph `PDG` Slicing)**: Resolves `COPYBOOK` `REDEFINES`, `PERFORM THRU` control flow, and `JCL` data dependencies into bounded domain slices;
2. **Stage 2 (`16× H200` Spec-First Transpilation)**: `DeepSeek-R1-70B` extracts formal business rules before `Qwen2.5-Coder-32B` emits idiomatic `Java 21 / Spring Batch`;
3. **Stage 3 (`COMP-3` Fixed-Point AST Verifier)**: Rejects IEEE-754 floats and enforces exact `BigDecimal` scale/rounding (`0.0%` decimal drift);
4. **Stage 4 (Golden-Master Shadow Replay)**: Replays mainframe `EBCDIC` batch tapes against containerized services with counterexample-guided repair (`99.4%` bit-exact equivalence), cutting `15M LOC` migration from `36` to **`9.5 months`** and saving **`$8.64M` (`-75.8%`)**.

---

## 2. Production Landing Checklist
- [ ] Enforce AST static rules mapping every `PIC S9(n)V9(m) COMP-3` field to explicit `BigDecimal` precision and `EBCDIC` collating comparators.
- [ ] Gate production cutover on `100%` bit-exact Golden-Master parallel batch replay across end-of-day and end-of-quarter close cycles.
