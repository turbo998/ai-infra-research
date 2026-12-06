import unittest
from experiments.enterprise_milestone_830_fortytwo_pillar_50round_golden_jubilee_bible.run import (
    evaluate_milestone_830_golden_jubilee,
)


class TestEnterpriseMilestone830GoldenJubilee(unittest.TestCase):
    def test_milestone_830_rollup(self) -> None:
        res = evaluate_milestone_830_golden_jubilee()
        self.assertEqual(res["guide_id"], 830)
        gt = res["grand_total_42_pillars"]
        self.assertEqual(gt["total_pillars"], 42)
        self.assertEqual(gt["total_rounds_in_shift"], 50)
        self.assertEqual(gt["total_bilingual_guides"], 832)
        self.assertEqual(gt["total_h5_labs"], 445)
        self.assertEqual(gt["baseline_total_gpus"], 3968)
        self.assertEqual(gt["optimized_total_gpus"], 1162)
        self.assertAlmostEqual(gt["net_3yr_savings_usd_m"], 216.53, places=2)


if __name__ == "__main__":
    unittest.main()
