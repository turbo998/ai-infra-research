import unittest
from experiments.enterprise_multimodal_vlm_epd_disaggregation_visual_cache_sizer.run import run_model


class TestEnterpriseMultimodalVLMEPDSizer753(unittest.TestCase):
    def test_multimodal_vlm_epd_753(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 753)
        best = res["options"][-1]
        self.assertEqual(best["l40s_gpus"], 8)
        self.assertEqual(best["h200_gpus"], 24)
        self.assertEqual(res["summary"]["h200_reduction_vs_colocated_pct"], 72.7)
        self.assertEqual(res["summary"]["three_year_savings_vs_colocated_usd"], 4_003_200)


if __name__ == "__main__":
    unittest.main()
