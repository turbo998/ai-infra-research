import unittest
from experiments.enterprise_wealth_management_investment_research_mifid2_advisory_sizer.run import run_model


class TestEnterpriseWealthManagementAdvisorySizer(unittest.TestCase):
    def test_wealth_suitability_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 717)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["suitability_violation_pct"], 0.0)
        self.assertEqual(hybrid["financial_ratio_accuracy_pct"], 99.8)
        self.assertEqual(res["wealth_metrics"]["research_time_reduction_pct"], 98.8)
        self.assertEqual(res["wealth_metrics"]["three_year_savings_pct"], 78.2)


if __name__ == "__main__":
    unittest.main()
