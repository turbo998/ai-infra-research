from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    concurrent_sandboxes = 5000
    spawns_per_sec = 400.0
    logical_ram_mb_per_vm = 2048
    shared_readonly_snapshot_mb = 1768
    dirty_delta_ram_mb_per_vm = 280
    ram_reduction_pct = round((1.0 - dirty_delta_ram_mb_per_vm / logical_ram_mb_per_vm) * 100.0, 1)  # 86.3%

    # Boot + Import Latency
    cold_vm_boot_import_ms = 2800.0
    cow_snapshot_spawn_ms = 110.0
    spawn_speedup_x = round(cold_vm_boot_import_ms / cow_snapshot_spawn_ms, 1)  # 25.5x

    # Fleet & 3-Yr TCO
    unshared_cpu_nodes = 160
    recommended_cpu_nodes = 24
    node_reduction_pct = round((1.0 - recommended_cpu_nodes / unshared_cpu_nodes) * 100.0, 1)  # 85.0%

    cloud_sandbox_3yr_tco_usd = 5_184_000.0  # 1.8M hrs/mo * $0.08 * 36
    unshared_vm_3yr_tco_usd = unshared_cpu_nodes * 18_000.0  # $2,880,000
    recommended_3yr_tco_usd = recommended_cpu_nodes * 18_000.0  # $432,000

    return {
        "experiment_id": "enterprise_agent_sandbox_firecracker_kata_gvisor_e2b_microvm_sizer",
        "workload": {
            "concurrent_sandboxes": concurrent_sandboxes,
            "spawns_per_sec": spawns_per_sec,
            "logical_ram_mb_per_vm": logical_ram_mb_per_vm,
        },
        "snapshot_and_density": {
            "cold_vm_boot_import_ms": cold_vm_boot_import_ms,
            "cow_snapshot_spawn_ms": cow_snapshot_spawn_ms,
            "spawn_speedup_x": spawn_speedup_x,
            "shared_readonly_snapshot_mb": shared_readonly_snapshot_mb,
            "dirty_delta_ram_mb_per_vm": dirty_delta_ram_mb_per_vm,
            "ram_reduction_pct": ram_reduction_pct,
        },
        "fleet_and_tco": {
            "unshared_cpu_nodes": unshared_cpu_nodes,
            "recommended_cpu_nodes": recommended_cpu_nodes,
            "node_reduction_pct": node_reduction_pct,
            "cloud_sandbox_3yr_tco_usd": cloud_sandbox_3yr_tco_usd,
            "unshared_vm_3yr_tco_usd": unshared_vm_3yr_tco_usd,
            "recommended_3yr_tco_usd": recommended_3yr_tco_usd,
            "savings_vs_cloud_usd": cloud_sandbox_3yr_tco_usd - recommended_3yr_tco_usd,
            "savings_vs_cloud_pct": round((1.0 - recommended_3yr_tco_usd / cloud_sandbox_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
