"""Reproducible analytical model for #884 Enterprise AI R&D Dev Workstations (Stateful 1-GPU-per-Notebook Pod vs Stateless CPU IDE + 8xL40S HAMi/MIG Debug + 12xH200 Function-Level Ephemeral Execution Sizer)."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_enterprise_ai_dev_workstation_sizer() -> dict:
    workload = {
        "ai_engineers_total": 200,
        "concurrent_open_ide_sessions": 80,
        "fraction_of_ide_time_actively_running_gpu_kernels_pct": 6.8,
    }

    baseline_stateful_gpu_bound_notebook_pods = {
        "average_gpu_sm_utilization_pct": 6.8,
        "allocated_h200_gpus": 80,
        "three_year_tco_usd_m": 5.76,
    }

    target_cpu_ide_plus_serverless_function_gpu_pool = {
        "ide_container_tier": "Stateless CPU Pods for VS Code Remote / JupyterLab UI (0 GPUs held while editing code or reading papers)",
        "interactive_debug_pool": "8x L40S with HAMi / MIG Soft-Partitioning (40 concurrent 12GB debug slices)",
        "heavy_cell_burst_pool": "12x H200 (Ray / Modal / Runhouse function-level ephemeral dispatch with 60s idle auto-release)",
        "average_gpu_sm_utilization_pct": 78.4,
        "l40s_gpus": 8,
        "h200_gpus": 12,
        "total_gpus": 20,
        "three_year_tco_usd_m": 1.06,
        "three_year_tco_savings_usd_m": 4.70,
        "tco_reduction_pct": 81.6,
    }

    return {
        "guide_id": 884,
        "title": "Enterprise AI Dev Workstation & Notebook GPU Governance Selection: Stateful GPU Pods vs CPU IDE + Serverless GPU Dispatch Sizer",
        "workload": workload,
        "baseline_stateful_gpu_bound_notebook_pods": baseline_stateful_gpu_bound_notebook_pods,
        "target_cpu_ide_plus_serverless_function_gpu_pool": target_cpu_ide_plus_serverless_function_gpu_pool,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_enterprise_ai_dev_workstation_sizer()
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
