from __future__ import annotations

import json
from pathlib import Path


def evaluate_milestone_815_thirty_pillar_grand_finale() -> dict:
    legacy_810_m = 209.492
    unified_810_m = 64.695

    legacy_811_m = 9.915
    unified_811_m = 2.736

    legacy_812_m = 4.779
    unified_812_m = 1.292

    legacy_813_m = 5.670
    unified_813_m = 1.103

    legacy_814_m = 8.648
    unified_814_m = 0.986

    batch14_legacy_m = round(legacy_811_m + legacy_812_m + legacy_813_m + legacy_814_m, 3)  # 29.012
    batch14_unified_m = round(
        unified_811_m + unified_812_m + unified_813_m + unified_814_m, 3
    )  # 6.117

    grand_legacy_3yr_m = round(legacy_810_m + batch14_legacy_m, 3)  # 238.504
    grand_unified_3yr_m = round(unified_810_m + batch14_unified_m, 3)  # 70.812
    grand_savings_3yr_m = round(grand_legacy_3yr_m - grand_unified_3yr_m, 3)  # 167.692

    return {
        "Guide_ID": "#815",
        "Milestone_815_Repository_Totals": {
            "Numbered_Guides": 815,
            "Total_Bilingual_Guides": 817,
            "Interactive_H5_Labs": 430,
            "HTML_Sizers_And_7Card_Decks": 1623,
            "Reproducible_Python_Models": 823,
            "Night_Shift_Rounds_Completed": 35,
        },
        "Batch14_Rollup_USD_M": {
            "Legacy_Batch14_3Yr_USD_M": batch14_legacy_m,
            "Unified_Batch14_3Yr_USD_M": batch14_unified_m,
            "Batch14_Savings_USD_M": round(batch14_legacy_m - batch14_unified_m, 3),
            "Batch14_Savings_Pct": round(
                (1.0 - batch14_unified_m / batch14_legacy_m) * 100.0, 1
            ),
        },
        "Thirty_Pillar_Grand_Rollup_USD_M": {
            "Legacy_Grand_Total_3Yr_USD_M": grand_legacy_3yr_m,
            "Unified_Grand_Total_3Yr_USD_M": grand_unified_3yr_m,
            "Net_3Yr_Savings_USD_M": grand_savings_3yr_m,
            "Net_Savings_Pct": round((grand_savings_3yr_m / grand_legacy_3yr_m) * 100.0, 1),
        },
    }


def main() -> None:
    results = evaluate_milestone_815_thirty_pillar_grand_finale()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
