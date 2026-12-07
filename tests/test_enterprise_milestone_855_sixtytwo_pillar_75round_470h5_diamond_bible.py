import unittest
from experiments.enterprise_milestone_855_sixtytwo_pillar_75round_470h5_diamond_bible.run import (
    evaluate_milestone_855_sixtytwo_pillar_bible,
)


class TestEnterpriseMilestone855SixtytwoPillarBible(unittest.TestCase):
    def test_milestone_855_totals(self) -> None:
        res = evaluate_milestone_855_sixtytwo_pillar_bible()
        self.assertEqual(res["guide_id"], 855)
        tot = res["grand_total_62_pillars"]
        self.assertEqual(tot["total_pillars"], 62)
        self.assertEqual(tot["total_rounds_completed"], 75)
        self.assertEqual(tot["total_bilingual_guides"], 857)
        self.assertEqual(tot["total_interactive_h5_labs"], 470)
        self.assertEqual(tot["baseline_total_gpus"], 5832)
        self.assertEqual(tot["target_total_gpus"], 1750)
        self.assertAlmostEqual(tot["net_three_year_tco_savings_usd_m"], 315.06, places=2)


if __name__ == "__main__":
    unittest.main()
