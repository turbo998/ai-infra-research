import unittest
from experiments.enterprise_milestone_805_watermarks_dlc_xgrammar_multimodal_master_bible.run import (
    evaluate_milestone_805_twenty_two_pillar_bible,
)


class TestMilestone805TwentyTwoPillarBible(unittest.TestCase):
    def test_milestone_805_rollup(self) -> None:
        res = evaluate_milestone_805_twenty_two_pillar_bible()
        self.assertEqual(res["Guide_ID"], "#805")
        self.assertEqual(res["Milestone_805_Repository_Totals"]["Numbered_Guides"], 805)
        self.assertEqual(res["Milestone_805_Repository_Totals"]["Total_Bilingual_Guides"], 807)
        self.assertEqual(res["Milestone_805_Repository_Totals"]["Interactive_H5_Labs"], 420)
        rollup = res["TwentyTwo_Pillar_Grand_Rollup_USD_M"]
        self.assertEqual(rollup["Legacy_Grand_Total_3Yr_USD_M"], 171.302)
        self.assertEqual(rollup["Unified_Grand_Total_3Yr_USD_M"], 54.246)
        self.assertEqual(rollup["Net_3Yr_Savings_USD_M"], 117.056)
        self.assertEqual(rollup["Net_Savings_Pct"], 68.3)


if __name__ == "__main__":
    unittest.main()
