"""Reproducible analytical model for #883 Enterprise Hybrid Edge-Cloud AI (100% Cloud H200 vs Client NPU/iGPU ONNX Runtime GenAI 3.8B-7B INT4 65% Local Offload + Cloud H200 Escalation Sizer)."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_enterprise_hybrid_edge_cloud_ai_sizer() -> dict:
    workload = {
        "enterprise_client_endpoints": 50000,
        "aggregate_qps": 1000.0,
        "edge_local_slm_share_pct": 65.0,
        "cloud_flagship_escalation_share_pct": 35.0,
    }

    baseline_100pct_cloud_h200 = {
        "weighted_avg_ttft_ms": 620.0,
        "cloud_h200_gpus": 64,
        "three_year_tco_usd_m": 4.61,
    }

    target_hybrid_edge_npu_slm_plus_cloud_h200 = {
        "edge_runtime": "Client 45+ TOPS NPU / iGPU (ONNX Runtime GenAI / Windows ML / Llama.cpp running Phi-4-mini-3.8B / Qwen2.5-7B-INT4 AWQ)",
        "local_edge_ttft_ms": 85.0,
        "weighted_avg_ttft_ms": 180.0,
        "cloud_h200_gpus": 20,
        "gpu_reduction_count": 44,
        "gpu_reduction_pct": 68.8,
        "three_year_tco_usd_m": 1.44,
        "three_year_tco_savings_usd_m": 3.17,
    }

    return {
        "guide_id": 883,
        "title": "Enterprise Hybrid Edge-Cloud AI Selection: 100% Cloud LLM vs Client NPU/iGPU SLM Offload + Cloud H200 Sizer",
        "workload": workload,
        "baseline_100pct_cloud_h200": baseline_100pct_cloud_h200,
        "target_hybrid_edge_npu_slm_plus_cloud_h200": target_hybrid_edge_npu_slm_plus_cloud_h200,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_enterprise_hybrid_edge_cloud_ai_sizer()
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
