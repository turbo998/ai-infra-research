import unittest
from experiments.enterprise_graphrag_hybrid_vector_knowledge_graph_sizer.run import run_model


class TestEnterpriseGraphRagHybridSizer(unittest.TestCase):
    def test_graphrag_indexing_and_online_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["indexing_and_query_efficiency"]["index_cost_reduction_pct"], 91.4, places=1)
        self.assertAlmostEqual(res["indexing_and_query_efficiency"]["hybrid_graphrag_multihop_accuracy_pct"], 93.8, places=1)
        self.assertEqual(res["fleet_and_tco"]["naive_h200_gpus"], 72)
        self.assertEqual(res["fleet_and_tco"]["hybrid_l40s_gpus"], 8)
        self.assertEqual(res["fleet_and_tco"]["hybrid_h200_gpus"], 16)
        self.assertEqual(res["fleet_and_tco"]["net_3yr_savings_usd"], 4_278_000.0)


if __name__ == "__main__":
    unittest.main()
