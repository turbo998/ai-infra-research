import unittest
from experiments.enterprise_milestone_810_twenty_six_pillar_30round_master_compendium.run import (
    evaluate_milestone_810_twenty_six_pillar_compendium,
)


class TestMilestone810TwentySixPillarCompendium(unittest.TestCase):
    def test_milestone_810_rollup(self) -> None:
        res = evaluate_milestone_810_twenty_six_pillar_compendium()
        self.assertEqual(res["Guide_ID"], "#810")
        self.assertEqual(res["Milestone_810_Repository_Totals"]["Numbered_Guides"], 810)
        self.assertEqual(res["Milestone_810_Repository_Totals"]["Total_Bilingual_Guides"], 812)
        self.assertEqual(res["Milestone_810_Repository_Totals"]["Interactive_H5_Labs"], 425)
        rollup = res["TwentySix_Pillar_Grand_Rollup_USD_M"]
        self.assertEqual(rollup["Legacy_Grand_Total_3Yr_USD_M"], 209.492)
        self.assertEqual(rollup["Unified_Grand_Total_3Yr_USD_M"], 64.695)
        self.assertEqual(rollup["Net_3Yr_Savings_USD_M"], 144.797)
        self.assertEqual(rollup["Net_Savings_Pct"], 69.1)


if __name__ == "__main__":
    unittest.main()
