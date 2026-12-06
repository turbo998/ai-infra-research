import unittest
from experiments.enterprise_milestone_815_thirty_pillar_35round_grand_finale_bible.run import (
    evaluate_milestone_815_thirty_pillar_grand_finale,
)


class TestMilestone815ThirtyPillarGrandFinale(unittest.TestCase):
    def test_milestone_815_rollup(self) -> None:
        res = evaluate_milestone_815_thirty_pillar_grand_finale()
        self.assertEqual(res["Guide_ID"], "#815")
        self.assertEqual(res["Milestone_815_Repository_Totals"]["Numbered_Guides"], 815)
        self.assertEqual(res["Milestone_815_Repository_Totals"]["Total_Bilingual_Guides"], 817)
        self.assertEqual(res["Milestone_815_Repository_Totals"]["Interactive_H5_Labs"], 430)
        rollup = res["Thirty_Pillar_Grand_Rollup_USD_M"]
        self.assertEqual(rollup["Legacy_Grand_Total_3Yr_USD_M"], 238.504)
        self.assertEqual(rollup["Unified_Grand_Total_3Yr_USD_M"], 70.812)
        self.assertEqual(rollup["Net_3Yr_Savings_USD_M"], 167.692)
        self.assertEqual(rollup["Net_Savings_Pct"], 70.3)


if __name__ == "__main__":
    unittest.main()
