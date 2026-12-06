from __future__ import annotations

import json
from pathlib import Path


def evaluate_milestone_805_twenty_two_pillar_bible() -> dict:
    legacy_800_m = 139.352
    unified_800_m = 42.341

    legacy_801_m = 7.560
    unified_801_m = 3.780

    legacy_802_m = 5.805
    unified_802_m = 2.927

    legacy_803_m = 6.300
    unified_803_m = 3.623

    legacy_804_m = 12.285
    unified_804_m = 1.575

    batch12_legacy_m = round(legacy_801_m + legacy_802_m + legacy_803_m + legacy_804_m, 3)  # 31.950
    batch12_unified_m = round(
        unified_801_m + unified_802_m + unified_803_m + unified_804_m, 3
    )  # 11.905

    grand_legacy_3yr_m = round(legacy_800_m + batch12_legacy_m, 3)  # 171.302
    grand_unified_3yr_m = round(unified_800_m + batch12_unified_m, 3)  # 54.246
    grand_savings_3yr_m = round(grand_legacy_3yr_m - grand_unified_3yr_m, 3)  # 117.056

    return {
        "Guide_ID": "#805",
        "Milestone_805_Repository_Totals": {
            "Numbered_Guides": 805,
            "Total_Bilingual_Guides": 807,
            "Interactive_H5_Labs": 420,
            "HTML_Sizers_And_7Card_Decks": 1603,
            "Reproducible_Python_Models": 813,
        },
        "Batch12_Rollup_USD_M": {
            "Legacy_Batch12_3Yr_USD_M": batch12_legacy_m,
            "Unified_Batch12_3Yr_USD_M": batch12_unified_m,
            "Batch12_Savings_USD_M": round(batch12_legacy_m - batch12_unified_m, 3),
            "Batch12_Savings_Pct": round(
                (1.0 - batch12_unified_m / batch12_legacy_m) * 100.0, 1
            ),
        },
        "TwentyTwo_Pillar_Grand_Rollup_USD_M": {
            "Legacy_Grand_Total_3Yr_USD_M": grand_legacy_3yr_m,
            "Unified_Grand_Total_3Yr_USD_M": grand_unified_3yr_m,
            "Net_3Yr_Savings_USD_M": grand_savings_3yr_m,
            "Net_Savings_Pct": round((grand_savings_3yr_m / grand_legacy_3yr_m) * 100.0, 1),
        },
    }


def main() -> None:
    results = evaluate_milestone_805_twenty_two_pillar_bible()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
