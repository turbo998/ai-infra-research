import unittest
from experiments.enterprise_milestone_950_rag20_platform_40round_atlas.run import evaluate_milestone_950_rag20_atlas


class TestEnterpriseMilestone950Rag20Atlas(unittest.TestCase):
    def test_milestone_950_totals_and_rag20(self) -> None:
        res = evaluate_milestone_950_rag20_atlas()
        self.assertEqual(res["guide_id"], 950)
        self.assertEqual(res["h5_id"], 565)
        self.assertEqual(res["repository_totals"]["total_bilingual_guides"], 952)
        self.assertEqual(res["repository_totals"]["interactive_h5_labs"], 565)
        gt = res["grand_total_40_rounds"]
        self.assertEqual(gt["baseline_gpus"] - gt["optimized_gpus"], gt["reclaimed_gpus"])
        self.assertAlmostEqual(gt["total_3yr_savings_usd_m"], 157.39, places=2)


if __name__ == "__main__":
    unittest.main()
