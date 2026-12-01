import unittest
from experiments.enterprise_milestone_720_sixteen_scenario_enterprise_ai_selection_bible.run import run_model


class TestEnterpriseMilestone720SixteenScenarioBible(unittest.TestCase):
    def test_milestone_720_portfolio_savings(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 720)
        summary = res["portfolio_summary"]
        self.assertEqual(summary["total_bilingual_guides_in_repo"], 722)
        self.assertEqual(summary["three_year_all_commercial_saas_tco_m_usd"], 169.66)
        self.assertEqual(summary["three_year_hybrid_architect_tco_m_usd"], 37.08)
        self.assertEqual(summary["three_year_net_savings_m_usd"], 132.58)
        self.assertEqual(summary["three_year_savings_pct"], 78.1)


if __name__ == "__main__":
    unittest.main()
