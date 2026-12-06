import unittest
from experiments.enterprise_coding_agent_swebench_repograph_fast_apply_sandbox_capacity_sizer.run import (
    evaluate_coding_agent_sizer,
)


class TestEnterpriseCodingAgentSizer(unittest.TestCase):
    def test_coding_agent_metrics(self) -> None:
        res = evaluate_coding_agent_sizer()
        self.assertEqual(res["guide_id"], 816)
        base = res["baseline_full_repo_rewrite"]
        tgt = res["target_repograph_fast_apply"]
        self.assertEqual(base["total_h200_gpus"], 144)
        self.assertEqual(tgt["total_h200_gpus"], 32)
        self.assertEqual(tgt["planner_h200_gpus"] + tgt["fast_apply_h200_gpus"], 32)
        self.assertLess(tgt["file_edit_latency_sec"], 1.5)
        self.assertGreater(tgt["swebench_verified_resolve_pct"], 65.0)
        self.assertAlmostEqual(tgt["three_year_savings_usd_m"], 8.06, places=2)


if __name__ == "__main__":
    unittest.main()
