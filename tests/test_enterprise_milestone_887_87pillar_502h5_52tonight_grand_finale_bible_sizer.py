import unittest
from experiments.enterprise_milestone_887_87pillar_502h5_52tonight_grand_finale_bible_sizer.run import (
    evaluate_enterprise_milestone_887_87pillar_bible_sizer,
)


class TestEnterpriseMilestone887GrandFinaleSizer(unittest.TestCase):
    def test_87pillar_grand_finale_metrics(self) -> None:
        res = evaluate_enterprise_milestone_887_87pillar_bible_sizer()
        self.assertEqual(res["guide_id"], 887)
        cum = res["cumulative_87_pillars"]
        self.assertEqual(cum["total_h5_labs"], 502)
        self.assertEqual(cum["total_pillars"], 87)
        self.assertEqual(cum["baseline_h200_gpus"], 7674)
        self.assertEqual(cum["target_optimized_gpus"], 2342)
        self.assertEqual(cum["reclaimed_gpus"], 5332)
        self.assertAlmostEqual(cum["three_year_tco_savings_usd_m"], 411.07, places=2)


if __name__ == "__main__":
    unittest.main()
