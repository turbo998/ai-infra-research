import unittest
from experiments.enterprise_agent_memory_mem0_zep_letta_vs_full_history_context_sizer.run import (
    evaluate_enterprise_agent_memory_sizer,
)


class TestEnterpriseAgentMemorySizer(unittest.TestCase):
    def test_enterprise_agent_memory_metrics(self) -> None:
        res = evaluate_enterprise_agent_memory_sizer()
        self.assertEqual(res["guide_id"], 876)
        base = res["baseline_full_64k_history_stuffing"]
        tgt = res["target_three_tier_mem0_zep_temporal_memory"]
        self.assertEqual(base["h200_gpus"], 72)
        self.assertEqual(tgt["total_gpus"], 20)
        self.assertEqual(tgt["temporal_fact_accuracy_pct"], 94.6)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.93, places=2)


if __name__ == "__main__":
    unittest.main()
