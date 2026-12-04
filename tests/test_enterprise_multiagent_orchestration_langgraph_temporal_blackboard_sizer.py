import unittest
from experiments.enterprise_multiagent_orchestration_langgraph_temporal_blackboard_sizer.run import run_model


class TestEnterpriseMultiAgentOrchestrationSizer(unittest.TestCase):
    def test_blackboard_token_cut_and_fleet_sizing(self) -> None:
        res = run_model()
        self.assertEqual(res["token_efficiency"]["group_chat_tokens_per_workflow"], 122400)
        self.assertEqual(res["token_efficiency"]["blackboard_tokens_per_workflow"], 21500)
        self.assertAlmostEqual(res["token_efficiency"]["token_reduction_pct"], 82.4, places=1)
        self.assertEqual(res["fleet_and_tco"]["naive_h200_gpus"], 96)
        self.assertEqual(res["fleet_and_tco"]["recommended_total_h200_gpus"], 24)
        self.assertEqual(res["fleet_and_tco"]["savings_vs_naive_usd"], 5_670_000.0)


if __name__ == "__main__":
    unittest.main()
