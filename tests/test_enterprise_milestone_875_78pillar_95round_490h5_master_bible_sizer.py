import unittest
from experiments.enterprise_milestone_875_78pillar_95round_490h5_master_bible_sizer.run import (
    evaluate_enterprise_milestone_875_78pillar_bible_sizer,
)


class TestEnterpriseMilestone875BibleSizer(unittest.TestCase):
    def test_78pillar_master_bible_metrics(self) -> None:
        res = evaluate_enterprise_milestone_875_78pillar_bible_sizer()
        self.assertEqual(res["guide_id"], 875)
        cum = res["cumulative_78_pillars"]
        self.assertEqual(cum["total_pillars"], 78)
        self.assertEqual(cum["baseline_h200_gpus"], 7146)
        self.assertEqual(cum["target_optimized_gpus"], 2174)
        self.assertEqual(cum["reclaimed_gpus"], 4972)
        self.assertAlmostEqual(cum["three_year_tco_savings_usd_m"], 381.67, places=2)


if __name__ == "__main__":
    unittest.main()
