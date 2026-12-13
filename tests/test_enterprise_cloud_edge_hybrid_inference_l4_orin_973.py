import unittest
from experiments.enterprise_cloud_edge_hybrid_inference_l4_orin_973.run import evaluate_cloud_edge_hybrid_973


class TestEnterpriseCloudEdgeHybrid973(unittest.TestCase):
    def test_cloud_edge_latency_and_wan_savings(self) -> None:
        res = evaluate_cloud_edge_hybrid_973()
        self.assertEqual(res["guide_id"], 973)
        self.assertEqual(res["h5_id"], 588)
        target = res["target_cloud_edge_hybrid"]
        self.assertEqual(target["edge_p95_latency_ms"], 18)
        self.assertEqual(target["cloud_hub_h200_gpus"], 8)
        self.assertAlmostEqual(target["savings_usd_m"], 2.56, places=2)


if __name__ == "__main__":
    unittest.main()
