import unittest
from experiments.enterprise_milestone_800_eighteen_pillar_802guide_chief_architect_encyclopedia.run import (
    evaluate_milestone_800_chief_architect_encyclopedia,
)


class TestMilestone800ChiefArchitectEncyclopedia(unittest.TestCase):
    def test_milestone_800_rollup(self) -> None:
        res = evaluate_milestone_800_chief_architect_encyclopedia()
        self.assertEqual(res["Guide_ID"], "#800")
        self.assertEqual(res["Milestone_800_Repository_Totals"]["Numbered_Guides"], 800)
        self.assertEqual(res["Milestone_800_Repository_Totals"]["Total_Bilingual_Guides"], 802)
        self.assertEqual(res["Milestone_800_Repository_Totals"]["Interactive_H5_Labs"], 415)
        rollup = res["Eighteen_Pillar_Grand_Rollup_USD_M"]
        self.assertEqual(rollup["Legacy_Grand_Total_3Yr_USD_M"], 139.352)
        self.assertEqual(rollup["Unified_Grand_Total_3Yr_USD_M"], 42.341)
        self.assertEqual(rollup["Net_3Yr_Savings_USD_M"], 97.011)
        self.assertEqual(rollup["Net_Savings_Pct"], 69.6)


if __name__ == "__main__":
    unittest.main()
