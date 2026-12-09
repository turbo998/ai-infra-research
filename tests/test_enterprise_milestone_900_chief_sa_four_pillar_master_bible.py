import unittest
from experiments.enterprise_milestone_900_chief_sa_four_pillar_master_bible.run import evaluate_milestone_900


class TestEnterpriseMilestone900(unittest.TestCase):
    def test_milestone_900_summary(self) -> None:
        res = evaluate_milestone_900()
        self.assertEqual(res["guide_id"], 900)
        self.assertEqual(res["h5_id"], 515)
        summary = res["portfolio_summary"]
        self.assertEqual(summary["total_bilingual_guides_in_repo"], 902)
        self.assertEqual(summary["total_interactive_h5_labs"], 515)
        self.assertEqual(summary["tonight_gpus_saved"], 616)
        self.assertAlmostEqual(summary["tonight_total_3yr_savings_usd_m"], 45.83, places=2)


if __name__ == "__main__":
    unittest.main()
