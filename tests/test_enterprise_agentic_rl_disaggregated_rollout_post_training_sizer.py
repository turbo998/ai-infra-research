from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_enterprise_agentic_rl_disaggregated_rollout_post_training_sizer() -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "experiments" / "enterprise_agentic_rl_disaggregated_rollout_post_training_sizer" / "run.py"
    subprocess.run([sys.executable, str(script)], check=True, cwd=root)

    results_path = script.parent / "results.json"
    assert results_path.exists()
    data = json.loads(results_path.read_text(encoding="utf-8"))

    assert data["deliverable_id"] == "#673"
    strats = {s["id"]: s for s in data["strategies"]}
    naive = strats["sync_colocated_naive"]
    hybrid = strats["hybrid_colocated_verl_ipc"]
    stale = strats["async_disagg_unbounded_stale"]
    rec = strats["disagg_async_staleness_bounded_recommended"]

    assert naive["straggler_bubble_pct"] == 61.4
    assert hybrid["straggler_bubble_pct"] == 48.2
    assert rec["straggler_bubble_pct"] == 6.8
    assert rec["effective_throughput_tok_s"] == 68400
    assert stale["final_pass_at_1_pct"] < 60.0
    assert rec["final_pass_at_1_pct"] == 72.4
    assert rec["rollout_gpus"] == 44 and rec["trainer_gpus"] == 20
    assert data["key_findings"]["throughput_speedup_vs_sync_naive_x"] == 4.82
    assert data["key_findings"]["campaign_cost_reduction_pct"] == 78.0
