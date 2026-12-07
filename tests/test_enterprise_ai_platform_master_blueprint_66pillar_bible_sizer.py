import unittest
from experiments.enterprise_ai_platform_master_blueprint_66pillar_bible_sizer.run import (
    evaluate_enterprise_ai_platform_66pillar_bible_sizer,
)


class TestEnterpriseAiPlatform66PillarBibleSizer(unittest.TestCase):
    def test_66pillar_master_bible_metrics(self) -> None:
        res = evaluate_enterprise_ai_platform_66pillar_bible_sizer()
        self.assertEqual(res["guide_id"], 860)
        cum = res["cumulative_66_pillars"]
        self.assertEqual(cum["total_pillars"], 66)
        self.assertEqual(cum["baseline_h200_gpus"], 6218)
        self.assertEqual(cum["target_optimized_gpus"], 1886)
        self.assertEqual(cum["reclaimed_gpus"], 4332)
        self.assertAlmostEqual(cum["three_year_tco_savings_usd_m"], 333.83, places=2)


if __name__ == "__main__":
    unittest.main()
