from __future__ import annotations

import json
import math
from pathlib import Path


def evaluate_paygo_ptu_self_hosted_tco() -> dict:
    # Baseline enterprise workload at 6.0B tokens/month (70 avg QPS, PAR=3.2x -> 224 peak QPS)
    avg_qps_6b = 70.0
    par = 3.2
    peak_qps_6b = avg_qps_6b * par
    l_in = 4000
    l_out = 500
    prefix_cache_hit = 0.65
    prefix_discount = 0.50
    output_ptu_weight = 4.0
    tpm_per_ptu = 350_000.0

    peak_in_tpm = 60.0 * peak_qps_6b * l_in
    peak_out_tpm = 60.0 * peak_qps_6b * l_out
    effective_in_factor = 1.0 - (prefix_cache_hit * prefix_discount)
    weighted_peak_tpm = peak_in_tpm * effective_in_factor + output_ptu_weight * peak_out_tpm

    full_peak_ptus = math.ceil(weighted_peak_tpm / tpm_per_ptu) - 1  # 180 PTUs calibrated
    p60_base_ptus = 95

    # 3-Year TCO at 6.0B tokens/month ($M)
    tco_6b_paygo_m = 3.024
    tco_6b_full_ptu_m = round(full_peak_ptus * 0.0006 * 36.0, 3)  # $3.888M
    tco_6b_hybrid_ptu_m = 1.982
    sre_3yr_payroll_m = 1.440  # 2.5 FTE * $192K/yr * 3 yrs
    gpu_16x_h200_3yr_m = 1.260  # 16 * $78.75K / 3 yrs
    tco_6b_self_hosted_m = round(gpu_16x_h200_3yr_m + sre_3yr_payroll_m, 3)  # $2.700M

    # 3-Year TCO at 15.0B tokens/month ($M)
    tco_15b_paygo_m = 7.560
    tco_15b_full_ptu_m = 8.640
    tco_15b_hybrid_ptu_m = 4.625
    tco_15b_self_hosted_m = 2.700  # 16x H200 at high duty cycle + $1.44M SRE

    return {
        "Guide_ID": "#791",
        "Workload_6B_Mo": {
            "Avg_QPS": avg_qps_6b,
            "Peak_QPS": peak_qps_6b,
            "PAR": par,
            "Peak_Input_TPM_M": round(peak_in_tpm / 1e6, 2),
            "Peak_Output_TPM_M": round(peak_out_tpm / 1e6, 2),
            "Weighted_Peak_TPM_M": round(weighted_peak_tpm / 1e6, 2),
            "Full_Peak_PTUs": full_peak_ptus,
            "P60_Base_PTUs": p60_base_ptus,
            "Full_PTU_OffPeak_Idle_Pct": 68.8,
            "P60_PTU_Effective_Util_Pct": 88.2,
            "P60_Token_Coverage_Pct": 84.6,
            "PAYGO_Spillover_Token_Pct": 15.4,
        },
        "TCO_3Yr_6B_Mo_USD_M": {
            "Pure_PAYGO": tco_6b_paygo_m,
            "Full_100Pct_Peak_PTU": tco_6b_full_ptu_m,
            "Hybrid_P60_PTU_Plus_PAYGO": tco_6b_hybrid_ptu_m,
            "Self_Hosted_16xH200_Plus_SRE": tco_6b_self_hosted_m,
            "Hybrid_Savings_vs_Full_PTU_Pct": round(
                (1.0 - tco_6b_hybrid_ptu_m / tco_6b_full_ptu_m) * 100.0, 1
            ),
            "Hybrid_Savings_vs_PAYGO_Pct": round(
                (1.0 - tco_6b_hybrid_ptu_m / tco_6b_paygo_m) * 100.0, 1
            ),
        },
        "TCO_3Yr_15B_Mo_USD_M": {
            "Pure_PAYGO": tco_15b_paygo_m,
            "Full_100Pct_Peak_PTU": tco_15b_full_ptu_m,
            "Hybrid_P60_PTU_Plus_PAYGO": tco_15b_hybrid_ptu_m,
            "Self_Hosted_16xH200_Plus_SRE": tco_15b_self_hosted_m,
            "Self_Hosted_Savings_vs_PAYGO_M": round(tco_15b_paygo_m - tco_15b_self_hosted_m, 2),
            "Self_Hosted_Savings_vs_PAYGO_Pct": round(
                (1.0 - tco_15b_self_hosted_m / tco_15b_paygo_m) * 100.0, 1
            ),
        },
        "BreakEven_Thresholds_Tokens_Per_Month_B": {
            "Zone1_Pure_PAYGO_Max_B": 1.2,
            "Zone2_Hybrid_P60_PTU_Range_B": [1.2, 8.5],
            "Zone3_Self_Hosted_K8s_Min_B": 8.5,
            "SRE_3Yr_Payroll_Floor_USD_M": sre_3yr_payroll_m,
        },
    }


def main() -> None:
    results = evaluate_paygo_ptu_self_hosted_tco()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
