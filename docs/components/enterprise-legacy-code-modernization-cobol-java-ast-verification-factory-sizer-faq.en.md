# Enterprise Legacy Code Modernization Factory (`COBOL / Mainframe / Java 6 → Cloud-Native Java 21 / Go`): PDG Topological Slicing, Business Spec Extraction & Differential Testing Sizer (#824)

> **Executive Summary (3-Minute Read)**: Modernizing a **`15M-LOC` legacy enterprise codebase (mainframe COBOL/CICS, PL/SQL stored procedures, monolithic Java 6)** by **dumping 12,000-line spaghetti modules into a `128K` LLM context window ("Translate this file to Java")** fails in production: shared `Copybook / REDEFINES` memory layouts, `PERFORM THRU / GO TO` control jumps, and `PIC S9(9)V99 COMP-3` packed decimals cause naive LLM translation to stall at **`38.0%` functional equivalence**, introduce **`22.5%` silent floating-point penny-rounding bugs**, and burn **`96× H200` GPUs (`$6.91M` GPU TCO, `$28.31M` total cost with manual rework over `30` months)** in blind retry loops. By architecting a **4-Stage Neuro-Symbolic Code Modernization Factory**—(1) **`ANTLR / Joern` Program Dependence Graph (PDG) Topological Slicing** (pruning `22%` dead code and decomposing monoliths into `350-LOC` leaf-to-root units), (2) **Intermediate Business-Rule Specification Extraction + Deterministic Type Rules (`COMP-3 → BigDecimal`, `EBCDIC → ASCII` collation)**, (3) **Automated Shadow I/O & Property-Based Differential Testing (`GnuCOBOL/JVM6` vs. `Java 21` across `1,000` fuzz inputs/slice in `1.2s`)**, and (4) **`88/12` Tiered Synthesis (`88%` on `32B-Coder FP8` + `12%` counterexample escalation to `DeepSeek-R1`)**—enterprises boost automated equivalence pass rates from `38.0%` to **`96.8%` (`+58.8 pts`)**, compress delivery from `30` to **`7.5` months (`4.0×` faster)**, and cut the GPU fleet from `96× H200` to **`24× H200` (`-75.0%`)**, saving **`$5.18M` in GPU infrastructure (`$19.85M` total program savings)**.

![Enterprise Legacy Code Modernization Factory Architecture](../../assets/svg/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ Naive `128K` Monolithic File Translation | ⚠️ Fixed-Line Chunking + LLM Self-Written JUnit | ✅ PDG Slicing + Spec Extraction + Differential Fuzzing + 88/12 Routing (Target) | Architectural Gain & Operating Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Decomposition Strategy** | 12,000-LOC raw file dump (drops branches) | 500-line physical split (breaks globals) | **Joern PDG leaf-to-root slicing (`350-LOC` units, prunes `22%` dead code)** | Explicit input/output state variables per slice |
| **Financial Decimal Precision** | `22.5%` `float/double` penny drift | `14.2%` drift | **`0.0%` drift (AST rule enforces `BigDecimal` + `EBCDIC` sort adapter)** | Bit-exact accounting parity |
| **Equivalence Verification** | LLM writes unit tests for its own code | Manual QA spot checks | **Differential execution (`GnuCOBOL/JVM6` vs `Java 21` on `1,000` fuzz vectors)** | Legacy binary serves as Ground Truth Oracle |
| **Automated Equivalence Rate** | `38.0%` | `58.5%` (self-test hallucination) | **`96.8%` (`+58.8 pts` verified pass rate)** | Only `3.2%` requires human architect sign-off |
| **15M-LOC Delivery Timeline** | `30.0 months` | `18.5 months` | **`7.5 months` (`4.0×` faster mainframe exit)** | Supports incremental strangler-fig cutover |
| **GPU Fleet & 3-Yr Cost** | **`96× H200`** (`$6.91M` GPU / `$28.31M` Total) | `56× H200` (`$4.03M` GPU) | **`24× H200` (`$1.73M` GPU, `-$5.18M` Infra / `-$19.85M` Total Saved)** | **`-75.0%` GPU fleet reduction** |

---

## 2. Deep-Dive Q&A for Cloud & AI Solution Architects

### Q1: Why must we never let the translating LLM write its own JUnit tests to verify legacy code migration?
* If an LLM misinterprets a COBOL `PERFORM VARYING` boundary or `REDEFINES` offset while generating Java code, it encodes that **exact same misconception into the `assertEquals` expectation** of its generated JUnit test—producing a `100%` green test suite that fails in production.
* Instead, **Differential Property-Based Fuzzing** executes both the original legacy binary (`GnuCOBOL / Mainframe replay`) and the newly synthesized `Java 21` method against `1,000` generated boundary vectors and recorded shadow payloads, feeding any byte-level mismatch back as a deterministic counterexample.

---

## 3. Mathematical Capacity Model & Architecture Comparison

$$\text{GPU}_{\text{Factory}} = \mathbf{14\times\text{H200 (32B-Coder FP8 Primary)}} + \mathbf{10\times\text{H200 (671B-R1 Counterexample Repair)}} = \mathbf{24\times\text{H200}} \quad (\text{vs. } 96\times\text{H200, }-75.0\%)$$

| Architecture Option | Verified Equivalence | Decimal Drift Rate | 15M-LOC Timeline | GPU Fleet | 3-Yr GPU TCO | Total Program Cost (incl. QA Labor) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Manual SI Consulting Rewrite** | N/A | `4.5%` | `36.0 mos` | `0` | `$0` | `$24.50M` |
| **B. Naive `128K` LLM Direct Translation** | `38.0%` | `22.5%` | `30.0 mos` | `96× H200` | `$6.91M` | `$28.31M` |
| **C. Line Chunking + Self-Written Tests** | `58.5%` | `14.2%` | `18.5 mos` | `56× H200` | `$4.03M` | `$16.80M` |
| **D. PDG Slicing + Differential Fuzz Factory (Target)** | **`96.8%` (`+58.8 pts`)** | **`0.0%`** | **`7.5 mos` (`4.0×`)** | **`24× H200` (`-75.0%`)** | **`$1.73M` (`-$5.18M`)** | **`$8.46M` (`-$19.85M` saved)** |

---

## 4. Production Go-Live Checklist & Companion Tools

- [ ] **Slice Monoliths via `Joern / ANTLR` PDG Leaf-to-Root Order** and strip unreachable dead code (`~22%`) before invoking LLM synthesis.
- [ ] **Gate Every Migrated Slice Behind a 1,000-Vector Differential Execution Harness** comparing legacy runtime outputs against new cloud-native code.
- 📱 **Interactive H5 Learning Lab**: [`docs/h5/legacy-code-modernization-cobol-java-factory-lab.html`](../h5/legacy-code-modernization-cobol-java-factory-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer.html`](../reports/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer-cards.html`](../reports/enterprise-legacy-code-modernization-cobol-java-ast-verification-factory-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_legacy_code_modernization_cobol_java_ast_verification_factory_sizer/run.py`](../../experiments/enterprise_legacy_code_modernization_cobol_java_ast_verification_factory_sizer/run.py)
