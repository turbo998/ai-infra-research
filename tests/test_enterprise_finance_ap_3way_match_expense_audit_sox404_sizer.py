import unittest
from experiments.enterprise_finance_ap_3way_match_expense_audit_sox404_sizer.run import run_model


class TestEnterpriseFinanceAp3WayMatchSox404Sizer(unittest.TestCase):
    def test_finance_close_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 727)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["sox404_unverified_journal_pct"], 0.0)
        self.assertEqual(hybrid["touchless_3way_match_pct"], 88.4)
        self.assertEqual(res["finance_metrics"]["close_time_reduction_pct"], 72.0)
        self.assertEqual(res["finance_metrics"]["three_year_savings_pct"], 77.0)


if __name__ == "__main__":
    unittest.main()
