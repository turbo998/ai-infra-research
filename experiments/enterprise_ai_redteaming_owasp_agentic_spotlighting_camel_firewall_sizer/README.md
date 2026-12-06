# Experiment #823: Enterprise AI Red-Teaming, OWASP Agentic Defense, Spotlighting + CaMeL & Cedar Sizer

Reproduces the quantitative metrics for Guide `#823` (`enterprise-ai-redteaming-owasp-agentic-spotlighting-camel-firewall-sizer-faq.md`):
- **Spotlighting + `CaMeL` Dual-LLM Control/Data Separation + `1.8ms` `Cedar` Taint Firewall**: Cuts Indirect Prompt Injection (XPIA) Attack Success Rate from `64.5%` to **`0.08%` (`-99.88%`)** with `0.0%` sandbox exfiltration.
- **Inline Latency & GPU Fleet (`800 QPS`)**: Cuts inline security latency from `+680ms` (`70B` Judge) to **`+14ms` (`-97.9%`)**, runs `100,000` nightly `PyRIT/Garak` red-team probes on `$0` tidal GPUs, and shrinks security GPUs from `48× H200` (`$7.06M` w/ risk) to **`12× H200` (`$0.86M`)**, saving **`$6.19M`**.
