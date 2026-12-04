import unittest
from experiments.enterprise_edge_cloud_hybrid_npu_slm_offload_router_sizer.run import run_model


class TestEnterpriseEdgeCloudHybridSizer(unittest.TestCase):
    def test_edge_cloud_hybrid_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["edge_and_hybrid_metrics"]["edge_decode_tps"], 42.1, places=1)
        self.assertAlmostEqual(res["edge_and_hybrid_metrics"]["hybrid_composite_accuracy_pct"], 95.1, places=1)
        self.assertEqual(res["fleet_and_tco"]["full_cloud_dc_h200_gpus"], 64)
        self.assertEqual(res["fleet_and_tco"]["hybrid_dc_h200_gpus"], 24)
        self.assertAlmostEqual(res["fleet_and_tco"]["h200_reduction_pct"], 62.5, places=1)
        self.assertEqual(res["fleet_and_tco"]["savings_vs_cloud_api_usd"], 4_590_000.0)


if __name__ == "__main__":
    unittest.main()
