import unittest
from experiments.enterprise_ai_search_generative_rec_multimodal_ecommerce_sizer.run import run_model


class TestEnterpriseAiSearchGenerativeRecSizer(unittest.TestCase):
    def test_search_rec_and_visual_factory_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["search_and_visual_metrics"]["rec_latency_speedup_x"], 8.75, places=2)
        self.assertAlmostEqual(res["search_and_visual_metrics"]["image_speedup_x"], 3.62, places=2)
        self.assertEqual(res["fleet_and_tco"]["total_naive_h200_gpus"], 120)
        self.assertEqual(res["fleet_and_tco"]["recommended_l40s_gpus"], 4)
        self.assertEqual(res["fleet_and_tco"]["recommended_total_h200_gpus"], 16)
        self.assertEqual(res["fleet_and_tco"]["savings_vs_cloud_usd"], 23_874_000.0)


if __name__ == "__main__":
    unittest.main()
