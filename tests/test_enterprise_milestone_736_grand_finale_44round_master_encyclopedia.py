import unittest
from experiments.enterprise_milestone_736_grand_finale_44round_master_encyclopedia.run import run_model


class TestEnterpriseMilestone736GrandFinaleEncyclopedia(unittest.TestCase):
    def test_grand_finale_736_summary(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 736)
        g = res["grand_summary"]
        self.assertEqual(g["total_bilingual_guides_in_repo"], 738)
        self.assertEqual(g["total_interactive_h5_labs"], 351)
        self.assertEqual(g["three_year_net_savings_m_usd"], 213.70)
        self.assertEqual(g["three_year_savings_pct"], 82.7)


if __name__ == "__main__":
    unittest.main()
