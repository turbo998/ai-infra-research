import unittest
from experiments.enterprise_milestone_740_complete_742guide_27scenario_master_bible.run import run_model


class TestEnterpriseMilestone740MasterBible(unittest.TestCase):
    def test_milestone_740_master_metrics(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 740)
        s = res["milestone_740_summary"]
        self.assertEqual(s["total_bilingual_guides_in_repo"], 742)
        self.assertEqual(s["total_interactive_h5_labs"], 355)
        self.assertEqual(s["three_year_net_savings_m_usd"], 238.60)
        self.assertEqual(s["three_year_savings_pct"], 83.1)


if __name__ == "__main__":
    unittest.main()
