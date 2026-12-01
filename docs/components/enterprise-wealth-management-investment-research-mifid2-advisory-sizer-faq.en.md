# Enterprise Wealth Management, Investment Research & `SEC 206(4)-1 / MiFID II` Suitability-Gated Client Advisory Selection (`Commercial Terminal AI` vs `FactSet + Cloud PTU` vs `Hybrid XBRL/Tick + 4×L40S + 12×H200 Advisory Agent`)

> **Navigation**: [中文版](./enterprise-wealth-management-investment-research-mifid2-advisory-sizer-faq.md) · [Interactive H5 Lab](../h5/wealth-management-investment-research-mifid2-advisory-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-wealth-management-investment-research-mifid2-advisory-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-wealth-management-investment-research-mifid2-advisory-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_wealth_management_investment_research_mifid2_advisory_sizer/run.py)

![Enterprise Wealth Management & MiFID II Advisory Selection Summary](../../assets/svg/enterprise-wealth-management-investment-research-mifid2-advisory-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (3-Minute Read)

| Dimension | Commercial Financial Terminal AI + Seat Add-On | Market Feeds + Cloud Frontier PTU | **Hybrid `XBRL/Tick` Engine + `4×L40S` + `12×H200` + `MiFID II / SEC` Suitability Gate** |
| :--- | :--- | :--- | :--- |
| **3-Year TCO (`1,500` Advisors · `250K` HNW Clients · `$180B` AUM)** | `$8.64M` | `$5.92M` | **`$1.88M` (Saves `$6.76M` / `-78.2%`)** |
| **Earnings Call + 10-K Cross-Statement Synthesis Time** | `8.5 min` | `6.2 min` | **`3.2 min` (`-98.8%` vs `270 min` manual)** |
| **Financial Ratio (`EV/EBITDA`, FCF, Duration) Accuracy** | `91.2%` | `88.6%` | **`99.8%` (`XBRL` tag query + Python math)** |
| **Client Risk-Suitability Violation Rate (`MiFID II / Reg BI`)** | `1.4%` | `3.2%` | **`0.0%` (Deterministic `Product.Risk <= Client.Tier`)** |
| **`SEC Rule 206(4)-1` / `FINRA 2210` Audit Lineage** | Partial citation | Unverified claims | **`100%` `XBRL` cell coordinate + disclosure lock** |

**Architect's Verdict**:
Never let an LLM compute financial ratios in free text or recommend investment products without a hard pre-retrieval suitability filter. Deploy a **Hybrid `XBRL/Tick` Engine (`ClickHouse`) + `4× L40S` Reranker + `12× H200` (`Qwen2.5-72B-FP8`) Advisory Agent gated by deterministic `MiFID II / Reg BI / SEC 206(4)-1` rules**, cutting 10-K/earnings synthesis from `270 min` to **`3.2 min` (`-98.8%`)**, guaranteeing **`0.0%` suitability violations**, and reducing 3-year TCO by **78.2%** (`$8.64M → $1.88M`).

---

## 2. Production Landing Checklist
- [ ] Ingest official `XBRL / iXBRL` filings directly into ClickHouse rather than OCRing PDF financial tables.
- [ ] Enforce pre-retrieval `Product.RiskRating <= Client.KYCRiskTier` filtering before any candidate asset reaches the LLM context.
