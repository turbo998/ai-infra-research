import unittest
from experiments.enterprise_milestone_945_thirtyfive_round_sa_cheatsheet.run import evaluate_milestone_945_cheatsheet


class TestEnterpriseMilestone945Cheatsheet(unittest.TestCase):
    def test_milestone_945_totals(self) -> None:
        res = evaluate_milestone_945_cheatsheet()
        self.assertEqual(res["guide_id"], 945)
        self.assertEqual(res["h5_id"], 560)
        self.assertEqual(res["repository_totals"]["total_bilingual_guides"], 947)
        self.assertEqual(res["repository_totals"]["interactive_h5_labs"], 560)
        gt = res["grand_total"]
        self.assertEqual(gt["baseline_gpus"] - gt["optimized_gpus"], gt["reclaimed_gpus"])
        self.assertAlmostEqual(gt["total_3yr_savings_usd_m"], 132.85, places=2)


if __name__ == "__main__":
    unittest.main()
