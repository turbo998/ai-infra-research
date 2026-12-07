import unittest
from experiments.enterprise_hybrid_edge_cloud_slm_npu_vs_cloud_h200_offload_tco_sizer.run import (
    evaluate_enterprise_hybrid_edge_cloud_ai_sizer,
)


class TestEnterpriseHybridEdgeCloudAiSizer(unittest.TestCase):
    def test_enterprise_hybrid_edge_cloud_metrics(self) -> None:
        res = evaluate_enterprise_hybrid_edge_cloud_ai_sizer()
        self.assertEqual(res["guide_id"], 883)
        base = res["baseline_100pct_cloud_h200"]
        tgt = res["target_hybrid_edge_npu_slm_plus_cloud_h200"]
        self.assertEqual(base["cloud_h200_gpus"], 64)
        self.assertEqual(tgt["cloud_h200_gpus"], 20)
        self.assertEqual(tgt["weighted_avg_ttft_ms"], 180.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.17, places=2)


if __name__ == "__main__":
    unittest.main()
