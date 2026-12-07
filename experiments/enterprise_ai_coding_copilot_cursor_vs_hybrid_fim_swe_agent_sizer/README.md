# Experiment #857: Enterprise AI Coding Platform (`GitHub Copilot / Cursor` vs. `Hybrid 8×L40S FIM + 16×H200 SWE Agent`) Sizer

Reproduces the quantitative metrics for Guide `#857` (`enterprise-ai-coding-copilot-cursor-vs-hybrid-fim-swe-agent-sizer-faq.md`):
- **85/15 Dual-Track Coding Architecture (`6,000` Developers · `260 QPS` FIM + `30 QPS` SWE Agent)**: Isolates sub-80ms keystroke Fill-in-the-Middle (`8× L40S` running `7B/14B FP8 + EAGLE-3 + 45ms debounce` at **`68ms P99 TTFT`** and **`42.5%` acceptance rate**) from multi-file SWE Agent reasoning (`16× H200` running `671B MoE + Repo-Graph AST + 7B Fast-Apply`).
- **Fleet & 3-Year TCO Impact**: Compresses serving hardware from `88× H200` (`$6.34M` monolithic `671B` pool where `68%` of slow `440ms` FIM calls are canceled by typing) or `$8.42M` (all-seat retail SaaS) down to **`16× H200 + 8× L40S = 24 GPUs` (`$1.34M`, `$6.22/dev/mo`, saving `$5.00M / -78.9%` vs. monolithic GPU fleet and `$7.08M` vs. retail SaaS)**.
