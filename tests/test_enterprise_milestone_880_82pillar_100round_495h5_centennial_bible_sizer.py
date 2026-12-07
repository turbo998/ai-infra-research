import unittest
from experiments.enterprise_milestone_880_82pillar_100round_495h5_centennial_bible_sizer.run import (
    evaluate_enterprise_milestone_880_82pillar_bible_sizer,
)


class TestEnterpriseMilestone880CentennialBibleSizer(unittest.TestCase):
    def test_82pillar_centennial_bible_metrics(self) -> None:
        res = evaluate_enterprise_milestone_880_82pillar_bible_sizer()
        self.assertEqual(res["guide_id"], 880)
        cum = res["cumulative_82_pillars"]
        self.assertEqual(cum["total_rounds"], 100)
        self.assertEqual(cum["total_pillars"], 82)
        self.assertEqual(cum["baseline_h200_gpus"], 7354)
        self.assertEqual(cum["target_optimized_gpus"], 2238)
        self.assertEqual(cum["reclaimed_gpus"], 5116)
        self.assertAlmostEqual(cum["three_year_tco_savings_usd_m"], 394.95, places=2)


if __name__ == "__main__":
    unittest.main()
