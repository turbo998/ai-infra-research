# Enterprise Cloud Token FinOps: Provisioned Throughput (`Azure Foundry PTU / AWS Bedrock / Alibaba Bailian`) Normalized `TPM` Formula (`W_out = 4.0×`), `P65 PTU + PAYGO Burst Spillover` & `AKS/K8s` Break-Even Sizer (`#671`)

> **Reader's Guide (3 Minutes for Key Takeaways, 10 Minutes for Normalized PTU Math & 3-Stage Break-Even)**
> - **Interactive H5 Study Lab**: [Open `cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-lab.html`](../h5/cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-lab.html)
> - **Interactive HTML Sizer**: [Open `enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer.html`](../reports/enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer.html)
> - **7-Card 4:5 Visual Deck**: [Open `enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-cards.html`](../reports/enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-cards.html)
> - **中文版本**: [阅读中文版指南 (`#671`)](./enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-faq.md)

![Cloud PTU vs Cached PAYGO vs K8s FinOps Sizer Summary](../../assets/svg/enterprise-cloud-ptu-vs-cached-paygo-vs-k8s-finops-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Overview)

For an enterprise AI platform processing **`18 Billion Tokens/month` (`14.4B` Input + `3.6B` Output, `3.4×` daytime peak-to-average burst ratio, `75%` shared System/RAG prefix)**, choosing the wrong capacity procurement strategy wastes `$600K–$890K/year`:

1. **The Three Enterprise Cloud Token FinOps Traps**:
   - **Trap 1 (Uncached Raw PAYGO = `$86,400/mo`)**: Paying full price on `75%` repeated prefixes while suffering noisy-neighbor TTFT variance during business peaks.
   - **Trap 2 (Sizing PTUs for `100%` 1-Minute Peak = `380 PTUs` · `$98,800/mo`)**: Because enterprise traffic peaks at `3.4×` the 24-hour average during `09:30–11:30` and `14:00–17:00`, provisioning `100%` peak PTUs leaves **`68.2%` of reserved capacity idle overnight and on weekends**.
   - **Trap 3 (Ignoring the `4.0×` Output Token PTU Weight)**: On managed PTU platforms (`Azure Foundry PTU / Bedrock / Bailian`), **`1` Output Token consumes `3×–4×` the PTU quota of `1` Input Token**. Sizing PTUs by unweighted `Input + Output TPM` causes `21.5%` `HTTP 429` throttling during reasoning/coding waves.
2. **The Architecture Fix: Apply the Normalized PTU Formula (`TPM_norm = TPM_in_miss + 0.25·TPM_in_hit + 4.0·TPM_out`) and Configure AI Gateway (`Azure APIM / Envoy / LiteLLM`) `P65 Base PTU (110 PTUs) + 35% Cached PAYGO Burst Spillover`, Cutting Cloud Spend by `62.8%` (`$98.8K → $36.8K/mo`, `0.0%` HTTP 429); or Transition to `Self-Hosted AKS/K8s (8× H200) + Cloud Spillover` Above `62%` Duty Cycle (`$24.2K/mo`, `-72.0%`, `$1.34/1M`)!**

---

## 2. Quantitative FinOps Decision Matrix (`18B Tokens/Month` · `4:1 In:Out` · `3.4× Peak`)

| Procurement & Architecture Model | Target 24h Duty Cycle | Reserved PTU / GPU Fleet | Avg Reserved Utilization | `HTTP 429` Error Rate | Monthly Total Spend | Blended Cost / `1M` Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| **1. Uncached Serverless `PAYGO`** | `< 25%` spiky / pilot | `0 PTU` | — | `0.0%` | `$86,400 / mo` | `$4.80 / 1M` |
| **2. `100%`-Peak Sized `PTU` (No Spillover)** | Anti-pattern (`68%` idle) | `380 PTUs` | `31.8%` | `0.0%` | `$98,800 / mo` | `$5.49 / 1M` |
| **3. `P65 Base PTU + Cached PAYGO Spillover`** | **`25% – 62%` enterprise cloud** | **`110 PTUs` + PAYGO burst** | **`84.5%`** | **`0.0%`** | **`$36,800 / mo` (`-62.8%`)** | **`$2.04 / 1M`** |
| **4. `Self-Hosted AKS 8×H200 + Cloud Spillover`** | **`> 62%` steady or sovereign** | **`8× H200` + PAYGO burst** | **`88.2%`** | **`0.0%`** | **`$24,200 / mo` (`-72.0%`)** | **`$1.34 / 1M`** |

---

## 3. Pre-Production Checklist

- [ ] **Size PTUs Using Normalized TPM (`W_out = 4.0×` and `75%` Prompt Cache Deduction)**: Never add Input and Output TPM 1:1.
- [ ] **Enforce Canonical Prefix Ordering (`Static System Prompt → Tools → Shared RAG Context → User Query`)**: Unlock `75%–90%` prompt cache discounts on both PTU and PAYGO tiers.
- [ ] **Configure Sub-2ms `HTTP 429 / Quota` Spillover in `Azure APIM / Envoy AI Gateway`**: Route P65 base traffic to reserved PTUs and overflow top `30%–40%` daytime spikes to Cached PAYGO.
