import unittest
from experiments.enterprise_multi_agent_orchestration_mcp_gateway_selection_901.run import evaluate_multi_agent_mcp_901


class TestEnterpriseMultiAgentMcp901(unittest.TestCase):
    def test_multi_agent_dag_and_mcp_pruning(self) -> None:
        res = evaluate_multi_agent_mcp_901()
        self.assertEqual(res["guide_id"], 901)
        self.assertEqual(res["h5_id"], 516)
        target = res["target_parallel_dag_scoped_blackboard"]
        self.assertEqual(target["tokens_per_workflow"], 22400)
        self.assertEqual(target["total_gpus"], 24)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 4.41, places=2)


if __name__ == "__main__":
    unittest.main()
