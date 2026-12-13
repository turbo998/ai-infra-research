# Cloud AI Flagship VM SKUs (`Azure ND GB200 v6 / ND H200 v5` vs. `AWS P5en / P6` vs. `Alibaba Lingjun AL128`) vs. Managed MaaS (`Foundry PTU / Bedrock GSU / Bailian MU`) TCO & Selection Guide (`#948`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-faq.md`)](enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#563`)**: **[Open Cloud GPU VM SKU Matrix, $/hr vs. $/1M Token Converter & MaaS PTU Crossover H5 Lab](../h5/azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-sizer.html](../reports/enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-cards.html](../reports/enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-cards.html)**
> 🔗 **Related Deep Dives**: [PAYGO/PTU/K8s Crossover (`#936`)](enterprise-paygo-ptu-k8s-tco-crossover-spillover-936-faq.en.md) · [Alibaba Cloud Full-Stack Review](../../docs/alibaba-cloud-ai-infra/README.en.md)

![Cloud AI VM SKUs vs Managed MaaS PTU TCO Sizer Summary](../../assets/svg/enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Never Select Cloud GPU SKUs by `$/GPU-hr` Alone — Size by `$/1M SLA-Compliant Tokens`**:
   - Renting `80 GB H100` VMs (`Azure ND H100 v5` / `AWS P5.48xlarge`) for `DeepSeek 671B FP8` (`685 GB` w/ MTP) overflows a single `640 GB` 8-GPU node, forcing 2-node splitting (`144× H100 = $9.92M`, `$0.068 / 1M`).
   - Upgrading to **`Azure ND H200 v5` / `AWS P5en.48xlarge` (`1,128 GB/node`, `4.8 TB/s`)** fits full `671B` inside a single node (`1.83×` per-GPU throughput), cutting the `1,000 QPS` fleet to **`80× H200 ($6.30M, $0.043 / 1M, saving -$3.62M / -36.5%)`**;
   - Upgrading to **`Azure ND GB200 v6` / `AWS P6-B200` (`NVL72 1.8 TB/s` copper spine + `NVFP4`)** lifts per-GPU throughput **`4.57×` (`8,450 tok/s/GPU`)**, requiring just **`36× GB200 ($3.62M, $0.019 / 1M, saving -$6.30M / -63.5%)`**!

| Cloud SKU / Service (`1,000 QPS @ 671B MoE`) | Node HBM & Bandwidth | Scale-Up / Scale-Out Fabric | Fleet Size & 3-Yr RI TCO | Unit Cost (`$/1M`) | Primary Enterprise Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Azure ND H100 v5` / `AWS P5`** | `640 GB` (`3.35 TB/s`) | `900 GB/s` NVLink · `3.2T` IB/EFAv2 | `144× H100` (`$9.92M`) | `$0.068 / 1M` | Legacy `≤70B` models or dedicated Prefill nodes |
| **✅ `Azure ND H200 v5` / `AWS P5en`** | **`1,128 GB` (`4.8 TB/s`)** | `900 GB/s` NVLink · `3.2T` IB/EFAv3 | **`80× H200` (`$6.30M`)** | **`$0.043 / 1M` (`-36.5%`)** | **Workhorse single-node `235B/400B/671B` serving** |
| **🚀 `Azure ND GB200 v6` / `AWS P6`** | **`13.8 TB/rack` (`8 TB/s`)** | **`72-GPU 1.8 TB/s NVLink 5`** · `800G` | **`36× GB200` (`$3.62M`)** | **`$0.019 / 1M` (`-72.1%`)** | **High-QPS `671B/1T MoE` & `<think>` reasoning** |
| **🎫 Managed MaaS (`PTU / GSU / MU`)** | Quota-based (Serverless ops) | Managed cloud fabric | Zero SRE labor (`<4.6B tok/mo`) | `$0.085–$0.180` | **Proprietary models (`GPT-4o/Claude`) or `<4.6B tok/mo`** |

---

## ✅ 2. Pre-Production Checklist

- [ ] Use **Managed MaaS (`PTU / GSU / MU` + `PAYGO` spillover)** for proprietary models or volumes `< 4.6B Tokens/Mo`;
- [ ] Choose **`ND H200 v5` / `P5en`** (`1,128 GB/node`) or **`ND GB200 v6` / `P6`** (`NVL72 + NVFP4`) over `80 GB H100` VMs for `235B–671B` MoE models.
