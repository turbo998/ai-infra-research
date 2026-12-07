import unittest
from experiments.enterprise_graphrag_lazygraphrag_lightrag_vs_global_map_reduce_tco_sizer.run import (
    evaluate_enterprise_graphrag_sizer,
)


class TestEnterpriseGraphragSizer(unittest.TestCase):
    def test_enterprise_graphrag_metrics(self) -> None:
        res = evaluate_enterprise_graphrag_sizer()
        self.assertEqual(res["guide_id"], 881)
        base = res["baseline_full_llm_graphrag_global_mapreduce"]
        tgt = res["target_lazygraphrag_lightrag_hybrid"]
        self.assertEqual(base["h200_gpus"], 80)
        self.assertEqual(tgt["total_gpus"], 20)
        self.assertEqual(tgt["p99_query_latency_sec"], 1.25)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 4.51, places=2)


if __name__ == "__main__":
    unittest.main()
