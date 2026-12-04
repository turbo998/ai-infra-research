from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    raw_corpus_tokens_b = 50.0
    duplicate_boilerplate_ratio = 0.42
    clean_corpus_tokens_b = round(raw_corpus_tokens_b * (1.0 - duplicate_boilerplate_ratio), 1)  # 29.0B tokens

    # Stage 1: Data Curation (CPU Spark vs NeMo Curator on 8x H200)
    cpu_spark_dedup_hours = 68.0
    gpu_nemo_curator_hours = 2.4
    dedup_speedup_x = round(cpu_spark_dedup_hours / gpu_nemo_curator_hours, 1)  # 28.3x

    # Stage 2: 70B SFT Memory & Compute (Full SFT vs LoRA r=64 + DPO)
    model_params_b = 70.0
    full_sft_static_vram_gb = int(model_params_b * 16)  # 1,120 GB (weights + grads + AdamW states)
    full_sft_total_vram_gb = 1760  # Including 16K activations + NCCL buffers -> 16x H200
    full_sft_gpu_hours = 16 * 48  # 768 GPU-hours
    lora_dpo_total_vram_gb = 340  # Fits on 4x H200
    lora_dpo_gpu_hours = 4 * 11  # 44 GPU-hours (-94.3%)

    # Stage 3: RL Alignment (Co-located Sync PPO vs verl Disaggregated GRPO on 24x Tidal H200)
    sync_ppo_hours = 51.3
    verl_grpo_hours = 18.0
    grpo_speedup_x = round(sync_ppo_hours / verl_grpo_hours, 2)  # 2.85x

    # Fleet & 3-Yr TCO
    dedicated_silo_h200_gpus = 48
    h200_3yr_tco_per_gpu = 78_750.0
    silo_3yr_tco_usd = dedicated_silo_h200_gpus * h200_3yr_tco_per_gpu  # $3,780,000
    tidal_dedicated_h200_gpus = 0  # Reuses 24x H200 freed at night by #764 KEDA autoscaling
    tidal_3yr_storage_ops_usd = 240_000.0

    return {
        "experiment_id": "enterprise_data_curation_dedup_lora_dpo_grpo_posttraining_sizer",
        "data_curation": {
            "raw_corpus_tokens_b": raw_corpus_tokens_b,
            "clean_corpus_tokens_b": clean_corpus_tokens_b,
            "pruned_boilerplate_pct": duplicate_boilerplate_ratio * 100.0,
            "cpu_spark_dedup_hours": cpu_spark_dedup_hours,
            "gpu_nemo_curator_hours": gpu_nemo_curator_hours,
            "dedup_speedup_x": dedup_speedup_x,
        },
        "memory_and_compute_70b": {
            "full_sft_static_vram_gb": full_sft_static_vram_gb,
            "full_sft_total_vram_gb": full_sft_total_vram_gb,
            "full_sft_gpu_hours": full_sft_gpu_hours,
            "lora_dpo_total_vram_gb": lora_dpo_total_vram_gb,
            "lora_dpo_gpu_hours": lora_dpo_gpu_hours,
            "sft_compute_reduction_pct": round((1.0 - lora_dpo_gpu_hours / full_sft_gpu_hours) * 100.0, 1),
            "verl_grpo_vllm_rollout_gpus": 16,
            "verl_grpo_fsdp_actor_gpus": 8,
            "grpo_speedup_x": grpo_speedup_x,
        },
        "quality_and_tco": {
            "full_sft_mmlu_drift_pts": -8.2,
            "recommended_mmlu_drift_pts": 0.4,
            "recommended_domain_accuracy_pct": 94.8,
            "dedicated_silo_h200_gpus": dedicated_silo_h200_gpus,
            "tidal_dedicated_h200_gpus": tidal_dedicated_h200_gpus,
            "silo_3yr_tco_usd": silo_3yr_tco_usd,
            "recommended_3yr_tco_usd": tidal_3yr_storage_ops_usd,
            "net_3yr_savings_usd": silo_3yr_tco_usd - tidal_3yr_storage_ops_usd,
            "net_3yr_savings_pct": round((1.0 - tidal_3yr_storage_ops_usd / silo_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
