import unittest
from experiments.enterprise_agent_memory_hierarchy_episodic_semantic_compaction_sizer.run import (
    evaluate_agent_memory_sizer,
)


class TestEnterpriseAgentMemorySizer(unittest.TestCase):
    def test_agent_memory_metrics(self) -> None:
        res = evaluate_agent_memory_sizer()
        self.assertEqual(res["guide_id"], 826)
        base = res["baseline_raw_transcript"]
        tgt = res["target_3tier_bitemporal_kg"]
        self.assertEqual(base["total_h200_gpus"], 112)
        self.assertEqual(tgt["total_h200_gpus"], 20)
        self.assertEqual(tgt["memory_tokens_injected"], 4320)
        self.assertGreater(tgt["long_horizon_recall_acc_pct"], 94.0)
        self.assertAlmostEqual(tgt["three_year_savings_usd_m"], 6.62, places=2)


if __name__ == "__main__":
    unittest.main()
