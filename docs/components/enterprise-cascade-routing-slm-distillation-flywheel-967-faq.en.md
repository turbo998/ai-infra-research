# Enterprise Small-to-Large Model Cascade Routing (**`RouteLLM` vs. `Logprob Margin Cascade`**) & `SLM` Distillation Flywheel Sizer (`#967`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-cascade-routing-slm-distillation-flywheel-967-faq.md`)](enterprise-cascade-routing-slm-distillation-flywheel-967-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#582`)**: **[Open 72% SLM Offload Calculator, RouteLLM vs. Logprob Cascade Matrix & Weekly Distillation Flywheel H5 Lab](../h5/cascade-routing-slm-distillation-flywheel-967-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-cascade-routing-slm-distillation-flywheel-967-sizer.html](../reports/enterprise-cascade-routing-slm-distillation-flywheel-967-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-cascade-routing-slm-distillation-flywheel-967-cards.html](../reports/enterprise-cascade-routing-slm-distillation-flywheel-967-cards.html)**
> 🔗 **Related Deep Dives**: [Open-Weight Model Families (`#932`)](enterprise-model-family-llama4-qwen3-deepseek-parallelism-932-faq.en.md) · [GenAI Observability & Langfuse v3 (`#954`)](enterprise-genai-observability-otel-langfuse-finops-954-faq.en.md)

![Enterprise Cascade Routing & SLM Distillation Flywheel Summary](../../assets/svg/enterprise-cascade-routing-slm-distillation-flywheel-967-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Routing `100%` of Enterprise Traffic to a `235B/671B` Flagship Model Wastes `68.8%` of GPU Compute**:
   - `72%` of production enterprise requests are routine classification, summarization, translation, or schema extraction tasks that do not require a `235B/671B` model (`64× H200 = $4.61M`).
2. **Two-Stage Confidence Cascade (`3.5 ms RouteLLM Classifier + First-3-Token Logprob Margin Check`) + Weekly Distillation Flywheel (`64 → 20× H200`, Saving `-$3.17M / -68.8%`)**:
   - Routing `80%` of requests first to a distilled `Qwen3-8B/14B FP8` pool (`4× H200`) and automatically escalating the `8%` of responses where the first-3-token logprob margin falls below threshold ($\Delta P < 0.35$) to the `235B/671B` teacher pool (`16× H200`) resolves **`72%` of total traffic on the SLM while retaining `98.8%` of flagship benchmark quality** and shrinking the fleet from `64× H200 ($4.61M)` to **`20× H200 ($1.44M, saving -$3.17M / -68.8%)`**.

| Routing Strategy (`400 QPS` Enterprise Hub) | Effective `SLM` Offload | Relative Benchmark Quality | Weighted `P95 TTFT` | 3-Year Fleet & TCO |
| :--- | :--- | :--- | :--- | :--- |
| **1. `100%` Flagship `235B/671B` Pool** | `0.0%` | `100.0%` | `380 ms` | `64× H200 ($4.61M)` |
| **2. Static Classifier + Un-Distilled `8B` SLM** | `65.0%` | `90.5%` (Fails hard edge cases) | `145 ms` | `24× H200 ($1.73M)` |
| **3. `Classifier + Logprob Cascade` + Distilled `8B/14B`** | **`72.0%`** | **`98.8%`** | **`132 ms` (`2.88×` faster)** | **`20× H200 ($1.44M, Saves -$3.17M / -68.8%)`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Pair pre-routing (`RouteLLM / DeBERTa`) with **runtime `logprobs` margin escalation** and harvest escalated teacher traces weekly from `Langfuse ClickHouse` to fine-tune the `8B/14B` student model.
