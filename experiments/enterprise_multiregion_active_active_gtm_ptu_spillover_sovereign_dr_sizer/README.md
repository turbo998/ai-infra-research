# Experiment #817: Enterprise Multi-Region Active-Active GTM & Sovereign DR Sizer

Reproduces the quantitative metrics for Guide `#817` (`enterprise-multiregion-active-active-gtm-ptu-spillover-sovereign-dr-sizer-faq.md`):
- **3-Region Follow-the-Sun Active-Active (`US-East 28 + EU-West 24 + APAC 24 = 76× H200`)** vs. **2N Passive Standby DR (`128× H200`)**: `-40.6%` GPUs, saving **`$4.49M`** over 3 years.
- **Availability & Failover**: `99.992%` composite SLA (`42 min/yr` vs `70.1 hr/yr` single-region), **`680ms` streaming circuit-breaker failover**, `0.08%` peak HTTP 429 drops, and `100%` GDPR/PIPL compliance via `4.5ms` Edge Sovereignty & PII Tokenization Gate.
