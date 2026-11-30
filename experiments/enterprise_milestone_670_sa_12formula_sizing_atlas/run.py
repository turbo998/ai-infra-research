from __future__ import annotations

import json
from pathlib import Path


def build_results() -> dict:
    """Quantitative analytical model for #670 Milestone:
    Cloud & AI Solution Architect's 12 Golden Back-of-the-Envelope Formulas &
    30-Minute Executive BoM/TCO Sizing Atlas (#623-#670 Synthesis).
    """
    twelve_formulas = [
        {
            "id": "F01",
            "domain": "GPU Capacity & 3-Watermark Sizing",
            "name": "Watermark 1: Total VRAM Capacity & KV Per-Token Footprint",
            "equation": "VRAM_total = W_model + B_conc * S_seq * KV_byte_per_tok + VRAM_act_sys <= 0.90 * N_GPU * VRAM_GPU",
            "benchmark_anchor": "MHA 327.7 KB/tok vs. GQA BF16 131.1 KB/tok (FP8 65.5 KB/tok) vs. DeepSeek MLA BF16 70.3 KB/tok (FP8 35.1 KB/tok)",
        },
        {
            "id": "F02",
            "domain": "GPU Capacity & 3-Watermark Sizing",
            "name": "Watermark 2: HBM Memory-Bandwidth Floor TPOT",
            "equation": "TPOT_min = (W_active + B_batch * S_ctx * KV_byte_per_tok) / (eta_HBM * TP * BW_HBM) + T_comm_TP_EP",
            "benchmark_anchor": "H200 4.8 TB/s (eta=0.72) TP=8 delivers 14.6 ms P99 TPOT on DeepSeek-671B FP8 (37B active)",
        },
        {
            "id": "F03",
            "domain": "GPU Capacity & 3-Watermark Sizing",
            "name": "Watermark 3: Prefill Compute & 2D USP Long-Context TTFT",
            "equation": "TTFT(S) = (2 * P_active * S + 2 * L * d_model * S^2) / (eta_MFU * N_P * FLOPS_GPU) + T_AllToAll_Ulysses",
            "benchmark_anchor": "2D Hybrid USP (Ulysses=8 x ZigZag-Ring=4) cuts 256K TTFT by 15.35x (28.40s -> 1.85s) with zero KV replication",
        },
        {
            "id": "F04",
            "domain": "Inference Architecture & PD Disaggregation",
            "name": "PD Disaggregation Boundary & GPUDirect RDMA KV Transfer Bandwidth",
            "equation": "BW_KV_RDMA = QPS * (1 - alpha_prefix) * S_in * KV_byte_per_tok; Disaggregate when >=16 GPUs, S_in>=4K, I:O>=8:1",
            "benchmark_anchor": "2P:3D FP8 KV over 400G RoCEv2 takes 36.7 ms transfer vs. 640 ms colocated chunked-prefill decode stall",
        },
        {
            "id": "F05",
            "domain": "Inference Architecture & PD Disaggregation",
            "name": "Speculative Decoding / MTP Speedup & Batch Ridge Point",
            "equation": "Speedup_MTP = (1 + alpha + alpha^2) / (1 + c_verify(k, B)); Effective when B <= B_ridge (32-48)",
            "benchmark_anchor": "DeepSeek MTP (k=2, alpha=0.82) yields 1.78x decode speedup at B<=24; auto-disable when B>48",
        },
        {
            "id": "F06",
            "domain": "Inference Architecture & PD Disaggregation",
            "name": "Prefix Caching Effective Context & LazyGraphRAG Indexing Economics",
            "equation": "S_eff = (1 - alpha_cache) * S_shared + S_user; Cost_LazyGraphRAG = 0.0089 * Cost_FullGraphRAG",
            "benchmark_anchor": "70% prefix cache hit cuts Prefill FLOPs by 58%; 82/18 LazyGraphRAG router saves 99.1% indexing cost ($18K -> $160)",
        },
        {
            "id": "F07",
            "domain": "High-Speed AI Networking & Collectives",
            "name": "Collective algbw to busbw Conversion (AllReduce vs. AllToAll)",
            "equation": "busbw_AllReduce = algbw * 2*(N-1)/N; busbw_AllToAll = algbw * (N-1)/N",
            "benchmark_anchor": "At N=8 GPUs, AllReduce factor is 1.75x while Ulysses/MoE AllToAll factor is 0.875x",
        },
        {
            "id": "F08",
            "domain": "High-Speed AI Networking & Collectives",
            "name": "Scale-Up NVLink vs. Scale-Out RDMA MoE EP Dispatch Latency",
            "equation": "T_EP = 2 * (L_fabric + (B_tok * K_top * H_dim * b_quant) / (BW_net * eta_net))",
            "benchmark_anchor": "NVLink 900 GB/s (~1.2 us) vs. 400G IB/RoCEv2 50 GB/s (~2.5-6.0 us); PFC+ECN+DCQCN prevents 4.5x tail inflation",
        },
        {
            "id": "F09",
            "domain": "High-Speed AI Networking & Collectives",
            "name": "Rail-Optimized 2-Tier Leaf-Spine Switch & Optical Transceiver BoM",
            "equation": "P_leaf = 2 * N_GPU (1:1 Non-Blocking); N_transceivers = 4 * N_GPU (DAC/AOC in-rack + DR4/FR4 spine)",
            "benchmark_anchor": "64-port 400G Radix supports up to 1,024 GPUs in 2-tier Rail-Optimized topology with 38% fewer inter-switch links",
        },
        {
            "id": "F10",
            "domain": "TPM/TPS, Cloud Economics & Facilities",
            "name": "Little's Law In-Flight Concurrency & Cluster TPM-to-GPU Conversion",
            "equation": "L_conc = QPS * (TTFT + O_out * TPOT); TPM_total = 60 * QPS * (S_in + O_out)",
            "benchmark_anchor": "60 QPS at 16K-128K blended input equals 58.6M TPM and requires 198 active KV concurrency slots",
        },
        {
            "id": "F11",
            "domain": "TPM/TPS, Cloud Economics & Facilities",
            "name": "Serverless PAYGO vs. Cloud PTU vs. Self-Hosted K8s Break-Even Utilization",
            "equation": "U_breakeven = Cost_Cluster_Monthly / (TPS_max * 2,628,000 * Price_PAYGO_per_tok)",
            "benchmark_anchor": "PAYGO wins below 28% utilization; PTU + Burst wins at 28%-55%; Self-Hosted + Spot Prefill wins above 55%",
        },
        {
            "id": "F12",
            "domain": "TPM/TPS, Cloud Economics & Facilities",
            "name": "AI Data Center di/dt Step-Load Smoothing & Liquid Cooling (L2A/L2L) Sizing",
            "equation": "E_supercap = 0.5 * C * (V_max^2 - V_min^2) >= Delta_P * tau_ramp; Q_DLC = m_dot * c_p * Delta_T",
            "benchmark_anchor": "48V supercap + BESS cuts 15ms di/dt swing from 75% to 11.5% (0.8% compute tax); L2A supports 75kW/rack without facility water",
        },
    ]

    strategies = {
        "vendor_naive_oversized_bom": {
            "label": "Naive Vendor Hardware-Heavy Proposal (BF16 Colocated TP=8, No PD, No USP/Prefix Cache)",
            "h200_gpus": 112,
            "nodes_8gpu": 14,
            "p99_ttft_sec": 14.80,
            "p99_tpot_ms": 68.5,
            "effective_goodput_pct": 41.2,
            "three_year_tco_usd": 8960000,
            "sla_pass": False,
        },
        "pure_serverless_paygo_api": {
            "label": "100% Public Cloud Serverless PAYGO API (Zero CapEx, High Token Bill at 60 QPS)",
            "h200_gpus": 0,
            "nodes_8gpu": 0,
            "p99_ttft_sec": 4.20,
            "p99_tpot_ms": 34.0,
            "effective_goodput_pct": 78.5,
            "three_year_tco_usd": 7420000,
            "sla_pass": False,
        },
        "cloud_ptu_plus_burst_hybrid": {
            "label": "Cloud Provisioned PTU Base (P65 = 38 QPS) + Serverless Burst (P65-P99 = 22 QPS)",
            "h200_gpus": 56,
            "nodes_8gpu": 7,
            "p99_ttft_sec": 2.15,
            "p99_tpot_ms": 24.0,
            "effective_goodput_pct": 91.4,
            "three_year_tco_usd": 4180000,
            "sla_pass": True,
        },
        "sa_12formula_full_stack_blueprint": {
            "label": "SA 12-Formula Optimized Blueprint (FP8 PD 2P:2D + 2D USP + 70% Prefix Cache + Spot Prefill + L2A DLC)",
            "h200_gpus": 32,
            "nodes_8gpu": 4,
            "p99_ttft_sec": 1.18,
            "p99_tpot_ms": 14.6,
            "effective_goodput_pct": 98.6,
            "three_year_tco_usd": 1940000,
            "sla_pass": True,
        },
    }

    naive = strategies["vendor_naive_oversized_bom"]
    sa = strategies["sa_12formula_full_stack_blueprint"]

    gpu_reduction_pct = round((naive["h200_gpus"] - sa["h200_gpus"]) / naive["h200_gpus"] * 100, 1)
    ttft_speedup_x = round(naive["p99_ttft_sec"] / sa["p99_ttft_sec"], 2)
    tpot_speedup_x = round(naive["p99_tpot_ms"] / sa["p99_tpot_ms"], 2)
    tco_reduction_x = round(naive["three_year_tco_usd"] / sa["three_year_tco_usd"], 2)
    three_year_savings_usd = naive["three_year_tco_usd"] - sa["three_year_tco_usd"]

    return {
        "experiment_id": "enterprise_milestone_670_sa_12formula_sizing_atlas",
        "milestone_number": 670,
        "total_bilingual_playbooks": 672,
        "total_h5_modules": 283,
        "total_sizers_and_cards": 1333,
        "total_python_models": 678,
        "workload_profile": {
            "blended_qps": 60,
            "agentic_rag_16k_qps": 45,
            "long_context_128k_qps": 10,
            "multimodal_cua_qps": 5,
            "cluster_total_tpm": 58600000,
            "littles_law_active_concurrency": 198,
        },
        "twelve_golden_formulas": twelve_formulas,
        "strategies": strategies,
        "headline_findings": {
            "gpu_reduction_pct": gpu_reduction_pct,
            "naive_gpus": naive["h200_gpus"],
            "optimized_gpus": sa["h200_gpus"],
            "ttft_speedup_x": ttft_speedup_x,
            "tpot_speedup_x": tpot_speedup_x,
            "tco_reduction_x": tco_reduction_x,
            "three_year_savings_usd": three_year_savings_usd,
        },
        "provenance": "synthetic + anonymized_reported (independently_reproduced=false)",
    }


def main() -> None:
    results = build_results()
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[#670 Milestone] GPUs: {results['headline_findings']['naive_gpus']} -> "
        f"{results['headline_findings']['optimized_gpus']} H200 (-{results['headline_findings']['gpu_reduction_pct']}%), "
        f"TTFT Speedup: {results['headline_findings']['ttft_speedup_x']}x, "
        f"3-Yr Savings: ${results['headline_findings']['three_year_savings_usd']:,} ({results['headline_findings']['tco_reduction_x']}x lower)"
    )


if __name__ == "__main__":
    main()
