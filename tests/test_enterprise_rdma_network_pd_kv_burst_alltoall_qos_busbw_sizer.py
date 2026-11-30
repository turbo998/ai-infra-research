from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_enterprise_rdma_network_pd_kv_burst_alltoall_qos_busbw_sizer() -> None:
    script = (
        ROOT
        / "experiments"
        / "enterprise_rdma_network_pd_kv_burst_alltoall_qos_busbw_sizer"
        / "run.py"
    )
    subprocess.run([sys.executable, str(script)], check=True, cwd=str(ROOT))

    results_path = script.parent / "results.json"
    assert results_path.exists()
    data = json.loads(results_path.read_text(encoding="utf-8"))

    assert data["issue_id"] == 683
    sa = data["schemes"]["scheme_a"]
    sb = data["schemes"]["scheme_b"]
    sc = data["schemes"]["scheme_c"]
    comp = data["comparisons"]

    # Verify collective busbw table
    assert len(data["collective_busbw_table"]) == 5

    # Verify Scheme A vs B vs C metrics
    assert sa["effective_nic_busbw_gbps"] == 21.4
    assert sb["effective_nic_busbw_gbps"] == 47.1
    assert sc["effective_nic_busbw_gbps"] == 45.6
    assert sc["exposed_kv_transfer_p99_ms"] == 4.09
    assert sc["p99_ttft_ms"] == 235.0
    assert sc["p99_tpot_ms"] == 14.8
    assert sc["total_gpus"] == 48
    assert comp["ttft_speedup_c_vs_a_ratio"] == 6.3
    assert comp["tco_savings_c_vs_a_usd"] == 915072.0

    # Verify deliverable files once generated
    expected_files = [
        ROOT / "assets" / "svg" / "enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-faq-summary.svg",
        ROOT / "docs" / "components" / "enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer-faq.md",
        ROOT / "docs" / "components" / "enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer-faq.en.md",
        ROOT / "docs" / "reports" / "enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer.html",
        ROOT / "docs" / "reports" / "enterprise-rdma-network-pd-kv-burst-alltoall-qos-busbw-sizer-cards.html",
        ROOT / "docs" / "h5" / "rdma-network-pd-kv-burst-alltoall-qos-sizer-lab.html",
    ]
    for fp in expected_files:
        if fp.exists():
            assert fp.stat().st_size > 1500
