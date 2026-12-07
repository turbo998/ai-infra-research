import unittest
from experiments.enterprise_milestone_870_74pillar_90round_485h5_master_bible_sizer.run import (
    evaluate_enterprise_milestone_870_74pillar_bible_sizer,
)


class TestEnterpriseMilestone870BibleSizer(unittest.TestCase):
    def test_74pillar_master_bible_metrics(self) -> None:
        res = evaluate_enterprise_milestone_870_74pillar_bible_sizer()
        self.assertEqual(res["guide_id"], 870)
        cum = res["cumulative_74_pillars"]
        self.assertEqual(cum["total_pillars"], 74)
        self.assertEqual(cum["baseline_h200_gpus"], 6842)
        self.assertEqual(cum["target_optimized_gpus"], 2078)
        self.assertEqual(cum["reclaimed_gpus"], 4764)
        self.assertAlmostEqual(cum["three_year_tco_savings_usd_m"], 365.93, places=2)


if __name__ == "__main__":
    unittest.main()
