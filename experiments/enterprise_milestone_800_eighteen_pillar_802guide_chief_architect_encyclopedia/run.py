from __future__ import annotations

import json
from pathlib import Path


def evaluate_milestone_800_chief_architect_encyclopedia() -> dict:
    # Domains I + II (#781-#795)
    legacy_domains_1_2_m = 105.352
    unified_domains_1_2_m = 36.299

    # Domain III (#796-#799)
    legacy_796_vectordb_m = 2.578
    unified_796_vectordb_m = 0.417

    legacy_797_quant_m = 10.080
    unified_797_quant_m = 1.824

    legacy_798_grpo_m = 4.488
    unified_798_grpo_m = 1.089

    legacy_799_reliability_m = 16.854
    unified_799_reliability_m = 2.712

    legacy_domain_3_m = round(
        legacy_796_vectordb_m + legacy_797_quant_m + legacy_798_grpo_m + legacy_799_reliability_m, 3
    )  # 34.000
    unified_domain_3_m = round(
        unified_796_vectordb_m
        + unified_797_quant_m
        + unified_798_grpo_m
        + unified_799_reliability_m,
        3,
    )  # 6.042

    grand_legacy_3yr_m = round(legacy_domains_1_2_m + legacy_domain_3_m, 3)  # 139.352
    grand_unified_3yr_m = round(unified_domains_1_2_m + unified_domain_3_m, 3)  # 42.341
    grand_savings_3yr_m = round(grand_legacy_3yr_m - grand_unified_3yr_m, 3)  # 97.011

    return {
        "Guide_ID": "#800",
        "Milestone_800_Repository_Totals": {
            "Numbered_Guides": 800,
            "Total_Bilingual_Guides": 802,
            "Interactive_H5_Labs": 415,
            "HTML_Sizers_And_7Card_Decks": 1593,
            "Reproducible_Python_Models": 808,
        },
        "Domain_III_Batch11_Rollup_USD_M": {
            "Legacy_Domain_III_3Yr_USD_M": legacy_domain_3_m,
            "Unified_Domain_III_3Yr_USD_M": unified_domain_3_m,
            "Domain_III_Savings_USD_M": round(legacy_domain_3_m - unified_domain_3_m, 3),
            "Domain_III_Savings_Pct": round(
                (1.0 - unified_domain_3_m / legacy_domain_3_m) * 100.0, 1
            ),
        },
        "Eighteen_Pillar_Grand_Rollup_USD_M": {
            "Legacy_Grand_Total_3Yr_USD_M": grand_legacy_3yr_m,
            "Unified_Grand_Total_3Yr_USD_M": grand_unified_3yr_m,
            "Net_3Yr_Savings_USD_M": grand_savings_3yr_m,
            "Net_Savings_Pct": round((grand_savings_3yr_m / grand_legacy_3yr_m) * 100.0, 1),
        },
    }


def main() -> None:
    results = evaluate_milestone_800_chief_architect_encyclopedia()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
