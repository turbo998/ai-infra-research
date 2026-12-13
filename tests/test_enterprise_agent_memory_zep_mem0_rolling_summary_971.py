import unittest
from experiments.enterprise_agent_memory_zep_mem0_rolling_summary_971.run import evaluate_agent_memory_rolling_summary_971


class TestEnterpriseAgentMemoryRollingSummary971(unittest.TestCase):
    def test_epoch_compaction_and_memory_savings(self) -> None:
        res = evaluate_agent_memory_rolling_summary_971()
        self.assertEqual(res["guide_id"], 971)
        self.assertEqual(res["h5_id"], 586)
        target = res["target_epoch_compaction_temporal_kg"]
        self.assertAlmostEqual(target["context_token_reduction_pct"], 91.4, places=1)
        self.assertEqual(target["optimized_h200_gpus"], 16)
        self.assertAlmostEqual(target["savings_usd_m"], 2.31, places=2)


if __name__ == "__main__":
    unittest.main()
