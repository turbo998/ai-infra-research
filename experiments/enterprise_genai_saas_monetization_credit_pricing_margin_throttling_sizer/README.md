# Experiment #834: Enterprise GenAI SaaS Monetization & Gross-Margin Sizer

Reproduces the quantitative metrics for Guide `#834` (`enterprise-genai-saas-monetization-credit-pricing-margin-throttling-sizer-faq.md`):
- **Hybrid Seat + Included Pro Credits + Unlimited `14B FP8` Graceful Fallback (`50,000` Seats)**: Lifts SaaS Gross Margin from `34.0%` to **`78.5%` (`+44.5 pts`)** and eliminates `18.5% → 0.0%` underwater seats.
- **`HTB + DRR` Weighted Token Fair Queuing**: Cuts noisy-neighbor burst P99 TTFT from `6,800ms` to **`420ms` (`16.2×` faster)** and shrinks serving fleet from `120× H200` (`$8.64M` COGS) to **`36× H200` (`$2.59M` COGS)**, saving **`$6.05M`** (`-70.0%`).
