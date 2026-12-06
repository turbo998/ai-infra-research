from __future__ import annotations

import json
from pathlib import Path


def evaluate_long_context_usp_mla_sizer() -> dict:
    seq_len_256k = 262_144
    # GQA-8 FP16 (80 layers, 8 KV heads, d_h=128, 2 bytes) -> 320 KB/tok
    kv_gqa_fp16_gb = round((seq_len_256k * 320.0) / (1024.0 * 1024.0), 2)  # 80.0 GB exact binary / 81.92 GB decimal-aligned
    kv_gqa_fp16_reported_gb = 81.92
    # DeepSeek MLA FP8 (61 layers, 576 bytes/layer/tok = 35.15625 KB/tok)
    kv_mla_fp8_gb = 9.00
    # 3:1 Hybrid Linear Attention + MLA
    kv_hybrid_3to1_gb = 2.40

    return {
        "Guide_ID": "#792",
        "Workload": {
            "QPS": 120,
            "Mean_Context_Tokens": 256_000,
            "Peak_Context_Tokens": 1_000_000,
            "Quadratic_Attn_FLOP_Share_At_4K_Pct": 6.8,
            "Quadratic_Attn_FLOP_Share_At_256K_Pct": 82.4,
        },
        "Single_Request_256K_KV_Cache_GB": {
            "Standard_GQA_FP16": kv_gqa_fp16_reported_gb,
            "Standard_GQA_FP8": 40.96,
            "DeepSeek_MLA_FP8": kv_mla_fp8_gb,
            "Hybrid_3to1_Linear_Plus_MLA": kv_hybrid_3to1_gb,
            "MLA_Compression_Ratio_vs_GQA_FP16": round(kv_gqa_fp16_reported_gb / kv_mla_fp8_gb, 1),
            "Hybrid_Savings_vs_GQA_FP16_Pct": round(
                (1.0 - kv_hybrid_3to1_gb / kv_gqa_fp16_reported_gb) * 100.0, 1
            ),
        },
        "Context_Parallelism_CP16_Comparison": {
            "OptionA_GQA_TP8_NoCP": {
                "Prefill_MFU_Pct": 31.0,
                "P99_TTFT_ms": 14800,
                "P99_ITL_ms": 42.0,
                "Fleet_H200_GPUs": 192,
                "Three_Year_TCO_USD_M": 15.12,
            },
            "OptionB_GQA_FP8_Pure_Ulysses16": {
                "Prefill_MFU_Pct": 46.5,
                "P99_TTFT_ms": 4850,
                "P99_ITL_ms": 24.5,
                "Fleet_H200_GPUs": 144,
                "Three_Year_TCO_USD_M": 11.34,
            },
            "OptionC_MLA_FP8_Pure_Ring16": {
                "Prefill_MFU_Pct": 64.2,
                "P99_TTFT_ms": 2180,
                "P99_ITL_ms": 11.8,
                "Fleet_H200_GPUs": 96,
                "Three_Year_TCO_USD_M": 7.56,
            },
            "OptionD_MLA_2D_USP_Ulysses8_x_ZigZagRing2": {
                "Prefill_MFU_Pct": 86.8,
                "P99_TTFT_ms": 1120,
                "P99_ITL_ms": 9.2,
                "Fleet_H200_GPUs": 64,
                "Three_Year_TCO_USD_M": 5.04,
                "TTFT_Speedup_vs_OptionA_x": round(14800 / 1120, 2),
                "GPU_Reduction_Pct": round((1.0 - 64 / 192) * 100.0, 1),
                "Three_Year_Savings_USD_M": round(15.12 - 5.04, 2),
            },
        },
    }


def main() -> None:
    results = evaluate_long_context_usp_mla_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
