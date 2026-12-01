import unittest
from experiments.enterprise_hr_talent_skills_graph_eu_ai_act_obo_sizer.run import run_model


class TestEnterpriseHrTalentSkillsGraphSizer(unittest.TestCase):
    def test_hr_parity_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 716)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["disparate_impact_ratio"], 0.98)
        self.assertEqual(hybrid["hr_ticket_deflection_pct"], 78.5)
        self.assertEqual(res["hr_metrics"]["shortlist_time_reduction_pct"], 82.1)
        self.assertEqual(res["hr_metrics"]["three_year_savings_pct"], 77.4)


if __name__ == "__main__":
    unittest.main()
