import unittest
from experiments.enterprise_multimodal_vlm_anyres_visual_token_epd_disaggregation_925.run import evaluate_multimodal_epd_disaggregation_925


class TestEnterpriseMultimodalEpdDisaggregation925(unittest.TestCase):
    def test_epd_disaggregation_metrics(self) -> None:
        res = evaluate_multimodal_epd_disaggregation_925()
        self.assertEqual(res["guide_id"], 925)
        self.assertEqual(res["h5_id"], 540)
        target = res["target_epd_three_way_disaggregation"]
        self.assertEqual(target["total_gpus"], 28)
        self.assertEqual(target["p99_itl_ms"], 11.6)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 2.99, places=2)


if __name__ == "__main__":
    unittest.main()
