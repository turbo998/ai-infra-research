import unittest
from experiments.enterprise_milestone_850_fiftyeight_pillar_70round_465h5_platinum_bible.run import (
    evaluate_milestone_850_fiftyeight_pillar_bible,
)


class TestEnterpriseMilestone850FiftyeightPillarBible(unittest.TestCase):
    def test_milestone_850_totals(self) -> None:
        res = evaluate_milestone_850_fiftyeight_pillar_bible()
        self.assertEqual(res["guide_id"], 850)
        tot = res["grand_total_58_pillars"]
        self.assertEqual(tot["total_pillars"], 58)
        self.assertEqual(tot["total_rounds_completed"], 70)
        self.assertEqual(tot["total_bilingual_guides"], 852)
        self.assertEqual(tot["total_interactive_h5_labs"], 465)
        self.assertEqual(tot["baseline_total_gpus"], 5472)
        self.assertEqual(tot["target_total_gpus"], 1640)
        self.assertAlmostEqual(tot["net_three_year_tco_savings_usd_m"], 297.99, places=2)


if __name__ == "__main__":
    unittest.main()
