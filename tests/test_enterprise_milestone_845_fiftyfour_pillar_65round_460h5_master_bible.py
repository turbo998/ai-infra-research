import unittest
from experiments.enterprise_milestone_845_fiftyfour_pillar_65round_460h5_master_bible.run import (
    evaluate_milestone_845_fiftyfour_pillar_bible,
)


class TestEnterpriseMilestone845FiftyfourPillarBible(unittest.TestCase):
    def test_milestone_845_totals(self) -> None:
        res = evaluate_milestone_845_fiftyfour_pillar_bible()
        self.assertEqual(res["guide_id"], 845)
        tot = res["grand_total_54_pillars"]
        self.assertEqual(tot["total_pillars"], 54)
        self.assertEqual(tot["total_rounds_completed"], 65)
        self.assertEqual(tot["total_bilingual_guides"], 847)
        self.assertEqual(tot["total_interactive_h5_labs"], 460)
        self.assertEqual(tot["baseline_total_gpus"], 5136)
        self.assertEqual(tot["target_total_gpus"], 1548)
        self.assertAlmostEqual(tot["net_three_year_tco_savings_usd_m"], 277.68, places=2)


if __name__ == "__main__":
    unittest.main()
