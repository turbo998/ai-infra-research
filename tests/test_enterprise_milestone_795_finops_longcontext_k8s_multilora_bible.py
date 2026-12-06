import unittest
from experiments.enterprise_milestone_795_finops_longcontext_k8s_multilora_bible.run import (
    evaluate_milestone_795_fourteen_pillar_bible,
)


class TestMilestone795FourteenPillarBible(unittest.TestCase):
    def test_milestone_795_rollup(self) -> None:
        res = evaluate_milestone_795_fourteen_pillar_bible()
        self.assertEqual(res["Guide_ID"], "#795")
        self.assertEqual(res["Milestone_Totals"]["Total_Bilingual_Guides"], 797)
        self.assertEqual(res["Milestone_Totals"]["Interactive_H5_Labs"], 410)
        self.assertEqual(res["Fleet_Comparison_GPUs"]["Unified_14Pillar_GPUs"], 384)
        self.assertEqual(res["Three_Year_TCO_Rollup_USD_M"]["Net_3Yr_Savings_USD_M"], 69.053)
        self.assertEqual(res["Three_Year_TCO_Rollup_USD_M"]["Net_Savings_Pct"], 65.5)


if __name__ == "__main__":
    unittest.main()
