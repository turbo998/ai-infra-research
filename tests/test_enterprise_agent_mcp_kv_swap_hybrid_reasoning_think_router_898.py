import unittest
from experiments.enterprise_agent_mcp_kv_swap_hybrid_reasoning_think_router_898.run import evaluate_agent_reasoning_898


class TestEnterpriseAgentReasoning898(unittest.TestCase):
    def test_agent_swap_and_think_router(self) -> None:
        res = evaluate_agent_reasoning_898()
        self.assertEqual(res["guide_id"], 898)
        self.assertEqual(res["h5_id"], 513)
        target = res["target_ddr5_swap_and_think_router"]
        self.assertEqual(target["empty_answer_rate_pct"], 0.0)
        self.assertEqual(target["fleet_h200_gpus"], 32)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 8.06, places=2)


if __name__ == "__main__":
    unittest.main()
