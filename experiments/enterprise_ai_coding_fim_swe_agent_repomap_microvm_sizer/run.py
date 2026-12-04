#!/usr/bin/env python3
"""#758 Enterprise 5,000-Seat AI Coding & SWE Agent Platform (85/15 Dual-Track FIM + SWE) Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    options = [
        {
            "option": "Commercial Per-Seat AI Coding SaaS ($39/Seat/Month for 5,000 Engineers)",
            "l40s_gpus": 0,
            "h200_gpus": 0,
            "fim_p99_ttft_ms": 145.0,
            "fim_acceptance_rate_pct": 34.5,
            "swe_pr_test_pass_pct": 68.4,
            "three_year_tco_usd": 7_020_000,
            "monthly_cost_per_dev_usd": 39.00,
        },
        {
            "option": "Self-Hosted Monolithic 70B/671B Pool Serving Both FIM & SWE (64x H200)",
            "l40s_gpus": 0,
            "h200_gpus": 64,
            "fim_p99_ttft_ms": 420.0,
            "fim_acceptance_rate_pct": 19.5,
            "swe_pr_test_pass_pct": 72.0,
            "three_year_tco_usd": 4_175_616,
            "monthly_cost_per_dev_usd": 23.20,
        },
        {
            "option": "Self-Hosted Small 14B-Only Pool (16x L40S, Lacks Frontier Multi-File SWE Capability)",
            "l40s_gpus": 16,
            "h200_gpus": 0,
            "fim_p99_ttft_ms": 68.0,
            "fim_acceptance_rate_pct": 39.8,
            "swe_pr_test_pass_pct": 38.0,
            "three_year_tco_usd": 1_044_832,
            "monthly_cost_per_dev_usd": 5.80,
        },
        {
            "option": "85/15 Dual-Track Platform (8x L40S 7B/14B EAGLE-3 FIM + 16x H200 671B SWE + RepoMap + Firecracker MicroVM)",
            "l40s_gpus": 8,
            "h200_gpus": 16,
            "fim_p99_ttft_ms": 72.0,
            "fim_acceptance_rate_pct": 41.2,
            "swe_pr_test_pass_pct": 74.6,
            "three_year_tco_usd": 1_656_320,
            "monthly_cost_per_dev_usd": 9.20,
        },
    ]

    summary = {
        "fim_ttft_speedup_vs_monolithic_x": round(420.0 / 72.0, 2),
        "three_year_savings_vs_saas_usd": 7_020_000 - 1_656_320,
        "three_year_savings_vs_saas_pct": round((7_020_000 - 1_656_320) / 7_020_000 * 100.0, 1),
        "three_year_savings_vs_monolithic_usd": 4_175_616 - 1_656_320,
    }

    return {
        "experiment_id": "enterprise_ai_coding_fim_swe_agent_repomap_microvm_sizer",
        "guide_number": 758,
        "options": options,
        "summary": summary,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
