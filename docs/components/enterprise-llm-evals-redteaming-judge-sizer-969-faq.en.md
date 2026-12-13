# Enterprise LLM Continuous Evaluation, CI/CD Regression Gates & Automated Red-Teaming (**`Promptfoo / PyRIT / Garak` vs. `Ragas / DeepEval`** & `14B` Rubric Judge) Sizer (`#969`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-llm-evals-redteaming-judge-sizer-969-faq.md`)](enterprise-llm-evals-redteaming-judge-sizer-969-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#584`)**: **[Open 500K-Assertion/Wk 2-Tier Eval Funnel Calculator, Promptfoo vs. Ragas vs. PyRIT Matrix & 14B Judge Calibration H5 Lab](../h5/llm-evals-redteaming-judge-sizer-969-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-llm-evals-redteaming-judge-sizer-969-sizer.html](../reports/enterprise-llm-evals-redteaming-judge-sizer-969-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-llm-evals-redteaming-judge-sizer-969-cards.html](../reports/enterprise-llm-evals-redteaming-judge-sizer-969-cards.html)**
> 🔗 **Related Deep Dives**: [Real-Time Guardrails & GPU TEE (`#961`)](enterprise-ai-guardrails-confidential-gpu-tee-961-faq.en.md) · [GenAI Observability & Langfuse v3 (`#954`)](enterprise-genai-observability-otel-langfuse-finops-954-faq.en.md)

![Enterprise LLM Evals & Automated Red-Teaming Summary](../../assets/svg/enterprise-llm-evals-redteaming-judge-sizer-969-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Calling a Frontier `235B / GPT-4o` Judge on Every Assertion Costs `$1.85M / 3-Yr` and Stalls CI/CD for `4.5 Hours`**:
   - Running `500,000` weekly regression and red-teaming samples (`2.5M` assertions/week) entirely through a frontier LLM Judge wastes GPU compute on `65%` of assertions (JSON schema validity, SQL syntax, tool parameter names, citation links) that should be checked deterministically in code.
2. **Two-Tier Evaluation Funnel (`65% Deterministic Code/AST Assertions + 35% 4×L40S Calibrated 14B Binary Rubric Judge`, Saving `-$1.70M / -91.9%`)**:
   - Executing `65%` of checks via **`Promptfoo` deterministic code/AST assertions (`$0` GPU cost)** and routing only the `35%` semantic checks (faithfulness, groundedness, safety) to a **calibrated `Qwen3-14B / Prometheus-2 FP8` binary (`0/1`) rubric judge on `4× L40S`** achieves **`0.94` Spearman correlation with human experts**, cuts PR regression gate duration **`19.3×` (`4.5h → 14 min`)**, and slashes 3-year eval TCO from `$1.85M` to **`$0.15M` (`-$1.70M / -91.9%`)**.

| Evaluation / Red-Teaming Tool | Primary Strength | Execution Speed | Best Enterprise Fit |
| :--- | :--- | :--- | :--- |
| **`Promptfoo` (MIT Open-Source)** | **Declarative CI/CD matrix gates, deterministic code assertions & OWASP Agentic red-teaming** | **⭐⭐⭐⭐⭐ Ultra-fast** | **Primary Git PR regression gate & baseline security scanner** |
| **`Ragas / DeepEval`** | **RAG faithfulness, context recall & groundedness unit tests** | ⭐⭐⭐ (Batch rubric tuning needed) | RAG retrieval and chunking optimization |
| **`Microsoft PyRIT`** | **Multi-turn adaptive adversarial red-teaming agent** | ⭐⭐⭐⭐ | Pre-release multi-turn jailbreak & social-engineering stress tests |
| **`NVIDIA Garak`** | Static vulnerability & encoding-bypass probe scanner | ⭐⭐⭐⭐⭐ | Rapid baseline model vulnerability auditing |

---

## ✅ 2. Pre-Production Checklist

- [ ] Replace `1–10` freeform Judge prompts with **atomic binary (`0/1`) sub-criteria rubrics** at `temperature = 0`, and run pairwise A/B evaluations in **both `(A, B)` and `(B, A)` orders** to eliminate position bias.
