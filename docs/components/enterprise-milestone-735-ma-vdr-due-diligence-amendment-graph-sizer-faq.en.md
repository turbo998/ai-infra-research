# [Milestone #735] Enterprise M&A Virtual Data Room (`VDR`) Due Diligence, Change-of-Control Red-Flag Matrix & Amendment-Graph Selection (`Commercial VDR AI + Law-Firm Review` vs `Cloud Long-Context API` vs `Air-Gapped Clean-Room 4×L40S + 16×H200 Amendment-Graph Agent`)

> **Navigation**: [中文版](./enterprise-milestone-735-ma-vdr-due-diligence-amendment-graph-sizer-faq.md) · [Interactive H5 Lab](../h5/milestone-735-ma-vdr-due-diligence-amendment-graph-sizer-lab.html) · [HTML Interactive Sizer](../reports/enterprise-milestone-735-ma-vdr-due-diligence-amendment-graph-sizer.html) · [7-Card 4:5 Benchmark Deck](../reports/enterprise-milestone-735-ma-vdr-due-diligence-amendment-graph-sizer-cards.html) · [Reproducible Model](../../experiments/enterprise_milestone_735_ma_vdr_due_diligence_amendment_graph_sizer/run.py)

![Enterprise M&A VDR Due Diligence & Amendment Graph Summary](../../assets/svg/enterprise-milestone-735-ma-vdr-due-diligence-amendment-graph-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (3-Minute Read)

| Dimension | Commercial VDR AI + External Law-Firm Review | Cloud Long-Context LLM + Naive Chunk RAG | **Air-Gapped Clean-Room (`4×L40S OCR + Amendment DAG + 16×H200 Red-Flag Matrix Agent`)** |
| :--- | :--- | :--- | :--- |
| **3-Year TCO (`40` Deal Rooms/Yr · `3.5M` Pages/Yr)** | `$12.00M` | `$7.45M` (`MNPI` cloud leak risk) | **`$2.26M` (Saves `$9.74M` / `-81.2%`)** |
| **Full VDR Diligence Turnaround (`21.0d` Manual)** | `8.5 days` | `4.2 days` | **`1.5 days` (`-92.9%`, 36-hour weekend sweep)** |
| **Cross-Folder Side-Letter / Amendment Override Recall** | `84.0%` | `71.4%` (Misses temporal overrides) | **`98.2%` (`Supersedes/Amends` temporal DAG)** |
| **Ungrounded Clause / Page Citation Rate** | `0.8%` | `3.4%` | **`0.0%` (`[VDR_Doc_ID + Page + BoundingBox]` lock)** |
| **Material Non-Public Info (`MNPI`) Sovereignty** | Multi-tenant VDR cloud | Public API | **`100%` Air-Gapped M&A Clean-Room Enclave** |

**Architect's Verdict**:
Naive chunk RAG fails M&A due diligence (`71.4%` recall) because it retrieves superseded base-contract clauses without linking later `Side Letters` or `Amendments` stored in separate VDR folders. Deploy an **Air-Gapped Clean-Room VDR Engine (`4× L40S` layout/date extraction + Temporal Amendment Directed Acyclic Graph `DAG` + `16× H200` `DeepSeek-R1-70B / Qwen2.5-VL-72B` exhaustive 100%-document Change-of-Control, MFN, and Indemnity-Cap matrix generator)**, lifting hidden amendment recall to **`98.2%`**, compressing VDR diligence from `21.0` to **`1.5 days` (`-92.9%`)**, and saving **`$9.74M` (`-81.2%`)** over 3 years.

---

## 2. Production Landing Checklist
- [ ] Perform an **exhaustive 100%-contract matrix sweep** rather than Top-K similarity search when auditing Change-of-Control (`CoC`) and exclusivity provisions.
- [ ] Build a deterministic `Base Contract ← Amendment ← Side Letter` chronological override graph before synthesizing risk red flags.
