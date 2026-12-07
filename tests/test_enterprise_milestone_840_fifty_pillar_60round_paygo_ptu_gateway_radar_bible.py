import unittest
from experiments.enterprise_milestone_840_fifty_pillar_60round_paygo_ptu_gateway_radar_bible.run import (
    evaluate_milestone_840_fifty_pillar_bible,
)


class TestEnterpriseMilestone840FiftyPillarBible(unittest.TestCase):
    def test_milestone_840_totals(self) -> None:
        res = evaluate_milestone_840_fifty_pillar_bible()
        self.assertEqual(res["guide_id"], 840)
        tot = res["grand_total_50_pillars"]
        self.assertEqual(tot["total_pillars"], 50)
        self.assertEqual(tot["total_rounds_completed"], 60)
        self.assertEqual(tot["total_bilingual_guides"], 842)
        self.assertEqual(tot["total_interactive_h5_labs"], 455)
        self.assertEqual(tot["baseline_total_gpus"], 4752)
        self.assertEqual(tot["target_total_gpus"], 1412)
        self.assertAlmostEqual(tot["net_three_year_tco_savings_usd_m"], 259.76, places=2)


if __name__ == "__main__":
    unittest.main()
