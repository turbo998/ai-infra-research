import unittest
from experiments.enterprise_coding_copilot_swe_agent_3tier_959.run import evaluate_coding_copilot_swe_agent_959


class TestEnterpriseCodingCopilotSweAgent959(unittest.TestCase):
    def test_3tier_coding_fleet_and_fim_latency(self) -> None:
        res = evaluate_coding_copilot_swe_agent_959()
        self.assertEqual(res["guide_id"], 959)
        self.assertEqual(res["h5_id"], 574)
        target = res["target_3tier_heterogeneous"]
        self.assertEqual(target["tier1_fim_p95_latency_ms"], 115)
        self.assertAlmostEqual(target["savings_usd_m"], 5.61, places=2)


if __name__ == "__main__":
    unittest.main()
