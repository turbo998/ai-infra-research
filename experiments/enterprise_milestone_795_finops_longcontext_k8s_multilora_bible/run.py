from __future__ import annotations

import json
from pathlib import Path


def evaluate_milestone_795_fourteen_pillar_bible() -> dict:
    # 3-Year TCO ($M) across the 5 conglomerate domains (#781-#795)
    legacy_core_790_m = 51.064
    unified_core_790_m = 14.157

    legacy_finops_791_m = 3.888
    unified_finops_791_m = 1.982

    legacy_longctx_792_m = 15.120
    unified_longctx_792_m = 5.040

    legacy_k8s_tas_793_m = 22.680
    unified_k8s_tas_793_m = 13.230

    legacy_multilora_794_m = 12.600
    unified_multilora_794_m = 1.890

    total_legacy_3yr_m = round(
        legacy_core_790_m
        + legacy_finops_791_m
        + legacy_longctx_792_m
        + legacy_k8s_tas_793_m
        + legacy_multilora_794_m,
        3,
    )  # 105.352
    total_unified_3yr_m = round(
        unified_core_790_m
        + unified_finops_791_m
        + unified_longctx_792_m
        + unified_k8s_tas_793_m
        + unified_multilora_794_m,
        3,
    )  # 36.299
    total_savings_3yr_m = round(total_legacy_3yr_m - total_unified_3yr_m, 3)  # 69.053

    legacy_total_gpus = 464 + 192 + 288 + 160  # 1,104
    unified_total_gpus = 128 + 64 + 168 + 24  # 384

    return {
        "Guide_ID": "#795",
        "Milestone_Totals": {
            "Numbered_Guides": 795,
            "Total_Bilingual_Guides": 797,
            "Interactive_H5_Labs": 410,
            "HTML_Sizers_And_7Card_Decks": 1583,
            "Reproducible_Python_Models": 803,
        },
        "Fleet_Comparison_GPUs": {
            "Legacy_Siloed_GPUs": legacy_total_gpus,
            "Unified_14Pillar_GPUs": unified_total_gpus,
            "Saved_GPUs": legacy_total_gpus - unified_total_gpus,
            "GPU_Reduction_Pct": round((1.0 - unified_total_gpus / legacy_total_gpus) * 100.0, 1),
        },
        "Three_Year_TCO_Rollup_USD_M": {
            "Legacy_Total_3Yr_USD_M": total_legacy_3yr_m,
            "Unified_Total_3Yr_USD_M": total_unified_3yr_m,
            "Net_3Yr_Savings_USD_M": total_savings_3yr_m,
            "Net_Savings_Pct": round((total_savings_3yr_m / total_legacy_3yr_m) * 100.0, 1),
        },
    }


def main() -> None:
    results = evaluate_milestone_795_fourteen_pillar_bible()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
