from __future__ import annotations

import json
from pathlib import Path


def evaluate_milestone_810_twenty_six_pillar_compendium() -> dict:
    legacy_805_m = 171.302
    unified_805_m = 54.246

    legacy_806_m = 15.120
    unified_806_m = 3.150

    legacy_807_m = 5.670
    unified_807_m = 1.260

    legacy_808_m = 7.560
    unified_808_m = 2.736

    legacy_809_m = 9.840
    unified_809_m = 3.303

    batch13_legacy_m = round(legacy_806_m + legacy_807_m + legacy_808_m + legacy_809_m, 3)  # 38.190
    batch13_unified_m = round(
        unified_806_m + unified_807_m + unified_808_m + unified_809_m, 3
    )  # 10.449

    grand_legacy_3yr_m = round(legacy_805_m + batch13_legacy_m, 3)  # 209.492
    grand_unified_3yr_m = round(unified_805_m + batch13_unified_m, 3)  # 64.695
    grand_savings_3yr_m = round(grand_legacy_3yr_m - grand_unified_3yr_m, 3)  # 144.797

    return {
        "Guide_ID": "#810",
        "Milestone_810_Repository_Totals": {
            "Numbered_Guides": 810,
            "Total_Bilingual_Guides": 812,
            "Interactive_H5_Labs": 425,
            "HTML_Sizers_And_7Card_Decks": 1613,
            "Reproducible_Python_Models": 818,
        },
        "Batch13_Rollup_USD_M": {
            "Legacy_Batch13_3Yr_USD_M": batch13_legacy_m,
            "Unified_Batch13_3Yr_USD_M": batch13_unified_m,
            "Batch13_Savings_USD_M": round(batch13_legacy_m - batch13_unified_m, 3),
            "Batch13_Savings_Pct": round(
                (1.0 - batch13_unified_m / batch13_legacy_m) * 100.0, 1
            ),
        },
        "TwentySix_Pillar_Grand_Rollup_USD_M": {
            "Legacy_Grand_Total_3Yr_USD_M": grand_legacy_3yr_m,
            "Unified_Grand_Total_3Yr_USD_M": grand_unified_3yr_m,
            "Net_3Yr_Savings_USD_M": grand_savings_3yr_m,
            "Net_Savings_Pct": round((grand_savings_3yr_m / grand_legacy_3yr_m) * 100.0, 1),
        },
    }


def main() -> None:
    results = evaluate_milestone_810_twenty_six_pillar_compendium()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
