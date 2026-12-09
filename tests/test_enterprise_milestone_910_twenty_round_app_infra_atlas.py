import unittest
from experiments.enterprise_milestone_910_twenty_round_app_infra_atlas.run import evaluate_milestone_910


class TestEnterpriseMilestone910(unittest.TestCase):
    def test_milestone_910_portfolio(self) -> None:
        res = evaluate_milestone_910()
        self.assertEqual(res["guide_id"], 910)
        self.assertEqual(res["h5_id"], 525)
        summary = res["portfolio_summary"]
        self.assertEqual(summary["total_bilingual_guides_in_repo"], 912)
        self.assertEqual(summary["total_interactive_h5_labs"], 525)
        self.assertAlmostEqual(summary["combined_21_round_savings_usd_m"], 98.71, places=2)


if __name__ == "__main__":
    unittest.main()
