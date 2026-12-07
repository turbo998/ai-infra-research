import unittest
from experiments.enterprise_milestone_885_86pillar_500h5_50tonight_master_bible_sizer.run import (
    evaluate_enterprise_milestone_885_86pillar_bible_sizer,
)


class TestEnterpriseMilestone885BibleSizer(unittest.TestCase):
    def test_86pillar_500h5_master_bible_metrics(self) -> None:
        res = evaluate_enterprise_milestone_885_86pillar_bible_sizer()
        self.assertEqual(res["guide_id"], 885)
        cum = res["cumulative_86_pillars"]
        self.assertEqual(cum["total_h5_labs"], 500)
        self.assertEqual(cum["tonight_rounds"], 50)
        self.assertEqual(cum["total_pillars"], 86)
        self.assertEqual(cum["baseline_h200_gpus"], 7642)
        self.assertEqual(cum["target_optimized_gpus"], 2334)
        self.assertEqual(cum["reclaimed_gpus"], 5308)
        self.assertAlmostEqual(cum["three_year_tco_savings_usd_m"], 409.35, places=2)


if __name__ == "__main__":
    unittest.main()
