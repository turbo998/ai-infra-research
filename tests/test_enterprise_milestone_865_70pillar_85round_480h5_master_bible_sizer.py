import unittest
from experiments.enterprise_milestone_865_70pillar_85round_480h5_master_bible_sizer.run import (
    evaluate_enterprise_milestone_865_70pillar_bible_sizer,
)


class TestEnterpriseMilestone865BibleSizer(unittest.TestCase):
    def test_70pillar_master_bible_metrics(self) -> None:
        res = evaluate_enterprise_milestone_865_70pillar_bible_sizer()
        self.assertEqual(res["guide_id"], 865)
        cum = res["cumulative_70_pillars"]
        self.assertEqual(cum["total_pillars"], 70)
        self.assertEqual(cum["baseline_h200_gpus"], 6506)
        self.assertEqual(cum["target_optimized_gpus"], 1962)
        self.assertEqual(cum["reclaimed_gpus"], 4544)
        self.assertAlmostEqual(cum["three_year_tco_savings_usd_m"], 350.04, places=2)


if __name__ == "__main__":
    unittest.main()
