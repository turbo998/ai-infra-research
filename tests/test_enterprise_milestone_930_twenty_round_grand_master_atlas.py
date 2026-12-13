import unittest
from experiments.enterprise_milestone_930_twenty_round_grand_master_atlas.run import evaluate_milestone_930_grand_master_atlas


class TestEnterpriseMilestone930GrandMasterAtlas(unittest.TestCase):
    def test_milestone_930_totals(self) -> None:
        res = evaluate_milestone_930_grand_master_atlas()
        self.assertEqual(res["guide_id"], 930)
        self.assertEqual(res["h5_id"], 545)
        self.assertEqual(res["repository_totals"]["total_bilingual_guides"], 932)
        self.assertEqual(res["repository_totals"]["interactive_h5_pages"], 545)
        self.assertEqual(res["combined_20_round_totals"]["total_saved_gpus"], 1052)
        self.assertAlmostEqual(res["combined_20_round_totals"]["total_three_year_savings_usd_m"], 77.20, places=2)


if __name__ == "__main__":
    unittest.main()
