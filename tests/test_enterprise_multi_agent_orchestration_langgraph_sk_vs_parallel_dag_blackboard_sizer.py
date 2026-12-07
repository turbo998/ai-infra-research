import unittest
from experiments.enterprise_multi_agent_orchestration_langgraph_sk_vs_parallel_dag_blackboard_sizer.run import (
    evaluate_enterprise_multi_agent_orchestration_sizer,
)


class TestEnterpriseMultiAgentOrchestrationSizer(unittest.TestCase):
    def test_enterprise_multi_agent_orchestration_metrics(self) -> None:
        res = evaluate_enterprise_multi_agent_orchestration_sizer()
        self.assertEqual(res["guide_id"], 871)
        base = res["baseline_sequential_full_history_broadcast"]
        tgt = res["target_langgraph_parallel_dag_scoped_blackboard"]
        self.assertEqual(base["h200_gpus"], 80)
        self.assertEqual(tgt["total_gpus"], 24)
        self.assertEqual(tgt["end_to_end_workflow_latency_sec"], 2.9)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 4.41, places=2)


if __name__ == "__main__":
    unittest.main()
