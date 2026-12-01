# 🏆 [Historic Milestone #730] Enterprise 2026–2027 Next-Gen AI Infrastructure & GPU Generational Upgrade Playbook (`Hopper H200 FP8` vs `Blackwell Ultra B300 288GB NVFP4` vs `AMD MI355X 288GB MXFP4` vs `70/30 Generational Hybrid`): Three-Watermark Shifts, DLC Retrofit ROI & `$0.042 → $0.014/1M` Token Sizer

> **Navigation**: [中文版](./enterprise-milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer-faq.md) · [Interactive H5 Lab](../h5/milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_milestone_730_h200_b300_mi355x_rubin_generational_tco_sizer/run.py)

![Historic Milestone #730 Generational GPU Fleet Upgrade & $0.014/1M Token Sizer](../../assets/svg/enterprise-milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (`732` Bilingual Guides · `345` Interactive H5 Labs · `1,453` Sizers/Decks · `738` Models)

| GPU Generation & Fleet Strategy | HBM Capacity & Bandwidth | Native Precision & Peak Compute | GPUs for `500 QPS` (`671B MoE + 70B`) | Rack Power & Cooling | Compliant Token Cost (`$/1M`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA HGX H200 (Hopper Workhorse)** | `141 GB HBM3e` · `4.8 TB/s` | `FP8` (`1,979 TFLOPS`) | `68× H200` | `42 kW/rack` (Air or DLC) | `$0.042 / 1M` (Baseline) |
| **AMD Instinct MI355X (CDNA4 288GB Node)** | `288 GB HBM3e` · `8.0 TB/s` | `MXFP4 / FP8` (`4,600+ TFLOPS`) | `32× MI355X` | `65 kW/rack` (Hybrid/DLC) | `$0.021 / 1M` (`2.0×` lower) |
| **NVIDIA Blackwell Ultra GB300 NVL72 / B300** | `288 GB HBM3e` · `8.0 TB/s` | `NVFP4` (`15,000 TFLOPS`) | `20× B300` | `132 kW/rack` (Mandatory DLC) | `$0.015 / 1M` (`2.8×` lower) |
| **70/30 Generational Hybrid (Air-Cooled `H200` Prefill/KV + DLC `B300/MI355X` `FP4` Decode)** | **`141G + 288G` Disaggregated** | **`FP8 Prefill + NVFP4/MXFP4 Decode`** | **`24 Mainline GPUs`** | **Avoids `$4.20M` DC Retrofit** | **`$0.014 / 1M` (`3.0×` lower)** |

**Architect's Verdict**:
Do not write off unamortized `H200` clusters or spend `$4.20M` retrofitting legacy `42 kW` air-cooled halls for `132 kW` liquid-cooled racks all at once. Deploy **Generational PD Disaggregation (`70/30` Hybrid)**: keep existing air-cooled **`H200` (`141GB FP8` + Host `DDR5`)** dedicated to compute-bound **Prefill & L2/L3 KV caching**, and stream compressed KV over `400G RDMA` to a compact liquid-cooled **`B300 / MI355X` (`288GB HBM3e`, `8.0 TB/s`, hardware `NVFP4/MXFP4`) Decode pool**, where a single 8-GPU node holds `2,304 GB` HBM (`671B` `4-bit` weights take only `~336 GB`, leaving `1,968 GB` for KV cache), cutting `$/1M Goodput Tokens` **`3.0×` (`$0.042 → $0.014/1M`)**.

---

## 2. Production Landing Checklist
- [ ] Repurpose existing `H100 / H200` air-cooled nodes into dedicated Stage-E/Stage-P Prefill and L2 DDR5 KV tiers rather than retiring them early.
- [ ] Keep MoE router gates and attention Q/K projections in `BF16/FP8` when enabling `NVFP4 / MXFP4` expert weights on `B300 / MI355X`.
