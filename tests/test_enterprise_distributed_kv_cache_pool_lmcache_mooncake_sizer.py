from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "enterprise_distributed_kv_cache_pool_lmcache_mooncake_sizer"))

from run import (  # noqa: E402
    build_summary_payload,
    compute_cacheblend_non_prefix_rag_gain,
    compute_kv_footprint_bytes_per_token,
    compute_offload_bandwidth_crossover,
    compute_session_kv_size_gb,
    evaluate_four_kv_pool_architectures,
    size_custom_distributed_kv_cluster,
)


def test_kv_footprint_and_session_size() -> None:
    assert compute_kv_footprint_bytes_per_token(80, 8, 128, 1) == 163840
    assert compute_kv_footprint_bytes_per_token(80, 8, 128, 2) == 327680

    fp8_24k = compute_session_kv_size_gb(seq_len=24576, bytes_per_elem=1)
    assert fp8_24k["kib_per_token"] == 160.0
    assert fp8_24k["session_mib"] == 3840.0
    assert fp8_24k["session_gib"] == 3.75
    assert fp8_24k["session_eng_gb"] == 3.84


def test_offload_bandwidth_crossover_law() -> None:
    rdma = compute_offload_bandwidth_crossover(
        seq_len=24576,
        recompute_prefill_ms=1180.0,
        session_kv_gb=3.84,
        link_bw_gbps=89.0,
        layer_pipeline_overlap_ratio=0.72,
    )
    assert rdma["critical_bandwidth_gb_per_s"] == 3.25
    assert rdma["raw_pull_ms"] == 43.1
    assert rdma["exposed_pull_ms"] == 12.1
    assert rdma["raw_speedup_vs_recompute"] == 27.38
    assert rdma["is_faster_than_recompute"] is True

    tcp = compute_offload_bandwidth_crossover(
        seq_len=24576,
        recompute_prefill_ms=1180.0,
        session_kv_gb=3.84,
        link_bw_gbps=2.2,
        layer_pipeline_overlap_ratio=0.095,
    )
    assert tcp["raw_pull_ms"] == 1745.5
    assert tcp["is_faster_than_recompute"] is False


def test_cacheblend_and_four_architectures() -> None:
    cb = compute_cacheblend_non_prefix_rag_gain()
    assert cb["strict_prefix_only_hit_pct"] == 7.8
    assert cb["rag_chunk_effective_reuse_pct"] == 84.6
    assert cb["overall_context_reuse_pct"] == 91.4

    archs = evaluate_four_kv_pool_architectures()
    assert len(archs) == 4
    stateless = archs[0]
    recommended = archs[3]
    assert stateless.total_gpus == 64
    assert recommended.total_gpus == 20
    assert recommended.p99_ttft_ms == 215.0
    assert recommended.overall_effective_kv_reuse_pct == 91.4
    assert recommended.total_annual_tco_usd == 358480.0

    sized = size_custom_distributed_kv_cluster()
    assert sized["recommended_total_h200_gpus"] <= 20
    payload = build_summary_payload()
    assert payload["Catalog_Number"] == 677
