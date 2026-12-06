from __future__ import annotations

import json
from pathlib import Path


def evaluate_confidential_ai_gpu_tee_sizer() -> dict:
    qps = 600
    tco_per_h200_3yr_m = 0.07875
    tco_per_b200_3yr_m = 0.114

    plaintext_h200_gpus = 64
    naive_cc_h200_gpus = 96
    tuned_ppcie_h200_gpus = 72
    blackwell_tee_io_b200_gpus = 24

    naive_3yr_tco_m = round(naive_cc_h200_gpus * tco_per_h200_3yr_m, 3)  # 7.560
    ppcie_3yr_tco_m = round(tuned_ppcie_h200_gpus * tco_per_h200_3yr_m, 3)  # 5.670
    b200_3yr_tco_m = round(blackwell_tee_io_b200_gpus * tco_per_b200_3yr_m, 3)  # 2.736

    return {
        "Guide_ID": "#808",
        "Workload": {
            "Sovereign_QPS": qps,
            "Host_CVM": "Intel TDX / AMD SEV-SNP",
            "Attestation_Protocol": "SPDM + NVIDIA NRAS Dual Attestation",
        },
        "TEE_Comparison": {
            "OptionA_Plaintext_H200_NonCompliant": {
                "PCIe_Effective_BW_GBs": 54.0,
                "NVLink_AllReduce_Penalty_Pct": 0.0,
                "P99_TTFT_ms": 160,
                "P99_ITL_ms": 10.2,
                "Fleet_GPUs": plaintext_h200_gpus,
                "Three_Year_TCO_USD_M": 5.040,
                "Zero_Trust_Compliant": False,
            },
            "OptionB_Unoptimized_Hopper_H200_CC_On": {
                "PCIe_Effective_BW_GBs": 17.2,
                "PCIe_BW_Drop_Pct": 68.1,
                "NVLink_AllReduce_Penalty_Pct": 28.5,
                "TEE_Hardware_Tax_Pct": 50.0,
                "P99_TTFT_ms": 285,
                "P99_ITL_ms": 15.4,
                "Fleet_GPUs": naive_cc_h200_gpus,
                "Three_Year_TCO_USD_M": naive_3yr_tco_m,
            },
            "OptionC_Tuned_Hopper_H200_PPCIE_PinnedRings": {
                "PCIe_Effective_BW_GBs": 44.8,
                "NVLink_AllReduce_Penalty_Pct": 6.4,
                "TEE_Latency_Tax_Pct": 8.6,
                "P99_TTFT_ms": 174,
                "P99_ITL_ms": 11.0,
                "Fleet_GPUs": tuned_ppcie_h200_gpus,
                "Three_Year_TCO_USD_M": ppcie_3yr_tco_m,
                "Savings_vs_Naive_CC_USD_M": round(naive_3yr_tco_m - ppcie_3yr_tco_m, 2),
            },
            "OptionD_Blackwell_B200_Native_LineRate_TEE_IO": {
                "PCIe_Effective_BW_GBs": 108.5,
                "NVLink_AllReduce_Penalty_Pct": 1.8,
                "TEE_Latency_Tax_Pct": 2.4,
                "P99_TTFT_ms": 164,
                "P99_ITL_ms": 5.8,
                "Fleet_GPUs": blackwell_tee_io_b200_gpus,
                "Three_Year_TCO_USD_M": b200_3yr_tco_m,
                "Savings_vs_Naive_CC_USD_M": round(naive_3yr_tco_m - b200_3yr_tco_m, 3),
                "Savings_vs_Naive_CC_Pct": round(
                    (1.0 - b200_3yr_tco_m / naive_3yr_tco_m) * 100.0, 1
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_confidential_ai_gpu_tee_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
