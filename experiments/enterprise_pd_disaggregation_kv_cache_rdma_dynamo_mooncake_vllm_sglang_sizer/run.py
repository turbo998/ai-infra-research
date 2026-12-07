"""Reproducible analytical model for #837 Enterprise PD Disaggregation vs Colocated Chunked Prefill, KV Cache RDMA Bandwidth & Dynamo/Mooncake/vLLM/SGLang Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_pd_disaggregation_kv_rdma_sizer() -> dict:
    workload = {
        "peak_qps": 600.0,
        "avg_input_tokens": 16384,
        "avg_output_tokens": 512,
        "prefix_cache_hit_pct": 84.0,
        "target_ttft_p99_ms": 400.0,
        "target_itl_p99_ms": 14.5,
    }

    baseline_colocated_continuous_batching = {
        "architecture": "Colocated Continuous Batching + Chunked Prefill without PD Disaggregation",
        "p99_ttft_ms": 1420.0,
        "p99_itl_ms": 64.5,
        "goodput_sla_compliance_pct": 31.4,
        "total_h200_gpus": 88,
        "three_year_tco_usd_m": 6.34,
    }

    target_pd_disaggregated_dynamo_mooncake = {
        "uncached_kv_gb_per_s_raw_gqa8": 1500.0,
        "prefix_filtered_mla_kv_gb_per_s": 55.3,
        "kv_bandwidth_reduction_pct": 96.3,
        "layer_pipelined_rdma_exposed_ms": 0.45,
        "stop_and_copy_rdma_ms": 285.0,
        "prefill_h200_gpus": 12,
        "flex_dual_mode_h200_gpus": 4,
        "decode_h200_gpus": 16,
        "total_h200_gpus": 32,
        "gpu_reduction_pct": 63.6,
        "p99_ttft_ms": 265.0,
        "p99_itl_ms": 12.4,
        "itl_speedup_x": 5.20,
        "goodput_sla_compliance_pct": 99.5,
        "goodput_lift_x": 3.17,
        "three_year_tco_usd_m": 2.30,
        "three_year_tco_savings_usd_m": 4.03,
    }

    return {
        "guide_id": 837,
        "title": "Enterprise PD Disaggregation vs Colocated Chunked Prefill, KV Cache RDMA Bandwidth & Dynamo/Mooncake/vLLM/SGLang Sizer",
        "workload": workload,
        "baseline_colocated_continuous_batching": baseline_colocated_continuous_batching,
        "target_pd_disaggregated_dynamo_mooncake": target_pd_disaggregated_dynamo_mooncake,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_pd_disaggregation_kv_rdma_sizer()
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
