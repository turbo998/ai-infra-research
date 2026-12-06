import unittest
from experiments.enterprise_hybrid_edge_cloud_onprem_appliance_burst_routing_sizer.run import (
    evaluate_hybrid_edge_cloud_sizer,
)


class TestEnterpriseHybridEdgeCloudSizer(unittest.TestCase):
    def test_hybrid_edge_cloud_metrics(self) -> None:
        res = evaluate_hybrid_edge_cloud_sizer()
        self.assertEqual(res["guide_id"], 828)
        base = res["baseline_cloud_centralized"]
        tgt = res["target_hybrid_78_22"]
        self.assertEqual(base["cloud_h200_gpus"], 88)
        self.assertEqual(tgt["cloud_h200_gpus"], 20)
        self.assertLess(tgt["edge_p99_latency_ms"], 20.0)
        self.assertAlmostEqual(tgt["three_year_savings_vs_cloud_usd_m"], 4.18, places=2)


if __name__ == "__main__":
    unittest.main()
