# Enterprise Structured Output (`XGrammar / llguidance`) & Zero-TTFT Streaming Speculative Guardrails Sizer Guide (#803)

> **Language / 语言**: [简体中文](./enterprise-structured-output-xgrammar-llguidance-and-streaming-guardrails-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/structured-output-xgrammar-llguidance-and-streaming-guardrails-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-structured-output-xgrammar-llguidance-and-streaming-guardrails-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-structured-output-xgrammar-llguidance-and-streaming-guardrails-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_structured_output_xgrammar_llguidance_and_streaming_guardrails_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Structured Output XGrammar/llguidance & Streaming Speculative Guardrails Sizer Summary](../../assets/svg/enterprise-structured-output-xgrammar-llguidance-and-streaming-guardrails-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Post-Generation JSON Retry + Serial `8B` Pre/Post Guardrails | Option B: Legacy Dynamic Regex FSM Masking (`+14.5ms/tok`) + Serial Shield | Option C: `XGrammar` Masking + Serial Blocking Pre/Post Guardrails | Option D: **`XGrammar / llguidance` (`38μs` PDA Bitmask) + Parallel Speculative Input Shield + `32-Tok` Streaming Output Shield (`2× H200 MIG`)** ✅ |
|---|---|---|---|---|
| **Target Agentic Workload** | **`1,000 QPS` MCP tool-calling & nested JSON Schema generation** ($V = 128,256$ vocabulary, requiring `100.0%` valid JSON and zero prompt-injection/PII leaks) | Same (evaluates regex transitions across `128,256` tokens dynamically on CPU per step) | Same (uses `XGrammar`, but runs input/output safety models synchronously in series) | Same (pre-separates `99.1%` context-independent tokens + overlaps `38μs` CPU bitmask with GPU kernels + runs `14ms` input guardrail in parallel with `160ms` LLM Prefill) |
| **First-Pass Valid JSON Rate** | **`88.2%`** ❌ (`11.8%` schema failure wastes **`18.5%` extra retry compute**) | **`100.0%`** | **`100.0%`** | **`100.0%` ✅ (`0.0%` retry compute waste)** |
| **Per-Token Mask Overhead (`ms/tok`)** | `0 ms/tok` (but retries inflate tail latency `2.4×`) | **`+14.50 ms / tok` ❌** (stalls GPU decode) | **`+0.04 ms / tok` ✅** | **`+0.038 ms / tok` (`38μs` on CPU, `<0.01ms` exposed after async GPU overlap) ✅** |
| **Guardrail Added Latency (`+TTFT`)** | **`+380.0 ms` ❌** (`190ms` pre + `190ms` post blocking) | **`+190.0 ms` ❌** | **`+190.0 ms` ❌** | **`+0.0 ms` ✅ (`14ms` input shield runs on `MIG 1g.18gb` concurrently during `160ms` LLM Prefill)** |
| **End-to-End `P99 TTFT` / `P99 ITL`** | `640 ms` ❌ / `18.2 ms` ❌ | `350 ms` ⚠️ / `24.8 ms` ❌ | `350 ms` ⚠️ / `10.4 ms` ✅ | **`160 ms` ✅ (`4.0×` faster) / `10.4 ms` ✅ (`96.2 tok/s`)** |
| **Total Fleet & 3-Year TCO (`1,000 QPS`)** | **`80× H200` (`$6.30M`)** (`56` main w/ retries + `24` guardrail GPUs) | **`88× H200` (`$6.93M`)** | **`56× H200` (`$4.41M`)** | **`46× H200` (`44` main + `2× H200 MIG` guardrails = `$3.62M`, saving `$2.68M / -42.5%`)** |

---

## 2. Core Architectural Deep Dive: `38μs` Pushdown Automata Bitmasking & `+0.0ms` Parallel Speculative Guardrails

### Q1: How do `XGrammar` and `llguidance` cut constrained decoding overhead by `380×` (`14.5ms ➔ 0.038ms`)?
Instead of scanning all `128,256` vocabulary tokens at runtime, **`XGrammar`** classifies **`99.1%` of tokens as Context-Independent** (pre-computing their bitmasks once at schema compilation time) and evaluates only the **`<0.9%` (`~1,100`) Context-Dependent boundary tokens** at runtime in **`38 microseconds (`0.038 ms`)** on CPU while the GPU executes the current step's transformer layers — guaranteeing **`100.0%` schema validity** with **`<0.01ms` exposed GPU latency** and eliminating `12× H200` (`$0.95M`) of retry waste.

### Q2: How does Parallel Speculative Guardrail execution eliminate `+380ms` of serial safety latency?
1. **Input Side (`+0.0ms` Added TTFT)**: The AI Gateway dispatches the prompt simultaneously to the main LLM Prefill pool (`160ms`) and to a lightweight `Prompt-Shield + Llama-Guard-3-1B (INT8)` running on **`2× H200 Hardware MIG` (`1g.18gb` slices, `14.0ms`)**. For the `99.4%` of safe requests, the guardrail approval arrives `146ms` before Prefill finishes; for the `0.6%` of malicious prompts, the gateway aborts the in-flight Prefill at `14ms`.
2. **Output Side (`32-Token` Sliding-Window Streaming Audit)**: Streams tokens immediately while asynchronously scanning `32-token` windows (`4.2ms` per window on `MIG`), cutting total fleet size from `80× H200` to **`46× H200` (`-$2.68M / -42.5%`)**.

---

## 3. Quantitative Decision Matrix (`1,000 QPS` Agentic JSON & Guardrail Pipeline)

| Metric | Option A: Retry + Serial `8B` Guard | Option B: Legacy FSM + Serial Guard | Option C: `XGrammar` + Serial Guard | Option D: **`XGrammar` + Parallel Speculative `MIG` Guard** ✅ |
|---|---|---|---|---|
| **First-Pass JSON Validity** | `88.2%` ❌ (`+18.5%` retry compute) | `100.0%` | `100.0%` | **`100.0%` ✅ (`0%` retry waste)** |
| **Per-Token Bitmask Overhead** | `0 ms` | `+14.50 ms / tok` ❌ | `+0.04 ms / tok` | **`+0.038 ms / tok` (`<0.01ms` exposed) ✅** |
| **Guardrail Added `TTFT`** | `+380.0 ms` ❌ | `+190.0 ms` ❌ | `+190.0 ms` ❌ | **`+0.0 ms` ✅ (`14ms` hidden inside `160ms` Prefill)** |
| **End-to-End `P99 TTFT` / `ITL`** | `640 ms` / `18.2 ms` ❌ | `350 ms` / `24.8 ms` ❌ | `350 ms` / `10.4 ms` | **`160 ms` ✅ / `10.4 ms` ✅** |
| **Total Fleet & 3-Year TCO** | `80× H200` (`$6.30M`) | `88× H200` (`$6.93M`) | `56× H200` (`$4.41M`) | **`46× H200` (`$3.62M` · Saves `$2.68M / -42.5%`)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Enable `XGrammar` or `llguidance` in `vLLM / SGLang` for All JSON Schema & MCP Tool Calls**: Eliminate `11.8%` schema parse retries and `+14.5ms/tok` legacy FSM stalls.
- [ ] **2. Fire Input Guardrails in Parallel with LLM Prefill (`Speculative Commit Gate`)**: Hide the `14ms` guardrail check inside the `160ms` LLM Prefill window for `+0.0ms` TTFT impact.
- [ ] **3. Host Compact `1B–3B` Input/Output Guardrails on `2× H200` Hardware `MIG` (`1g.18gb`)**: Avoid burning `24` dedicated whole GPUs on synchronous `8B` safety checks.
