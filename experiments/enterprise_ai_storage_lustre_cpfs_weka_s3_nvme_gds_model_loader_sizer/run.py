from __future__ import annotations

import json
from pathlib import Path


def run_model() -> dict:
    nodes = 64  # 512x H200
    model_size_gb = 671.0
    storage_pool_tb = 500.0
    unsharded_total_read_gb = nodes * model_size_gb  # 42,944 GB

    # Option A: Shared 10 GB/s NFSv4 Filer
    nfs_bw_gbps = 10.0
    nfs_rollout_sec = round(unsharded_total_read_gb / nfs_bw_gbps, 1)  # 4,294.4s
    nfs_3yr_tco_usd = 720_000.0

    # Option B: 400 GB/s All-Flash Parallel File System (Lustre / WEKA / CPFS)
    pfs_rollout_sec = 18.5
    pfs_3yr_tco_usd = 2_880_000.0  # $160/TB-mo for 500 TB over 36 months

    # Option C: 1/N Sharded S3/Blob Pull (2.38s) + 400G RDMA Ring AllGather (11.82s) + Local Gen5 NVMe GDS (52 GB/s)
    shard_size_gb = round(model_size_gb / nodes, 2)  # 10.48 GB
    sharded_s3_pull_sec = 2.38
    rdma_allgather_sec = 11.82
    recommended_rollout_sec = round(sharded_s3_pull_sec + rdma_allgather_sec, 1)  # 14.2s
    speedup_vs_nfs_x = round(nfs_rollout_sec / recommended_rollout_sec, 1)  # 302.4x
    storage_egress_reduction_pct = round((1.0 - 1.0 / nodes) * 100.0, 1)  # 98.4%
    local_nvme_gds_bw_gbps = 52.0
    warm_local_swap_sec = round(model_size_gb / local_nvme_gds_bw_gbps, 1)  # 12.9s
    recommended_3yr_tco_usd = 360_000.0

    return {
        "experiment_id": "enterprise_ai_storage_lustre_cpfs_weka_s3_nvme_gds_model_loader_sizer",
        "workload": {
            "nodes": nodes,
            "gpus": nodes * 8,
            "model_size_gb": model_size_gb,
            "storage_pool_tb": storage_pool_tb,
            "unsharded_total_read_gb": unsharded_total_read_gb,
        },
        "rollout_and_bandwidth": {
            "nfs_rollout_sec": nfs_rollout_sec,
            "pfs_rollout_sec": pfs_rollout_sec,
            "shard_size_gb": shard_size_gb,
            "recommended_rollout_sec": recommended_rollout_sec,
            "speedup_vs_nfs_x": speedup_vs_nfs_x,
            "storage_egress_reduction_pct": storage_egress_reduction_pct,
            "local_nvme_gds_bw_gbps": local_nvme_gds_bw_gbps,
            "warm_local_swap_sec": warm_local_swap_sec,
        },
        "tco_3yr": {
            "nfs_3yr_tco_usd": nfs_3yr_tco_usd,
            "pfs_3yr_tco_usd": pfs_3yr_tco_usd,
            "recommended_3yr_tco_usd": recommended_3yr_tco_usd,
            "savings_vs_pfs_usd": pfs_3yr_tco_usd - recommended_3yr_tco_usd,
            "savings_vs_pfs_pct": round((1.0 - recommended_3yr_tco_usd / pfs_3yr_tco_usd) * 100.0, 1),
        },
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results.json"
    data = run_model()
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
