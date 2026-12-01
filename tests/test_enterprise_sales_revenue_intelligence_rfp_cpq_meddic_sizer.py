import unittest
from experiments.enterprise_sales_revenue_intelligence_rfp_cpq_meddic_sizer.run import run_model


class TestEnterpriseSalesRevenueRfpCpqSizer(unittest.TestCase):
    def test_sales_rfp_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 726)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["unapproved_sla_security_claim_pct"], 0.0)
        self.assertEqual(hybrid["cpq_margin_floor_breach_pct"], 0.0)
        self.assertEqual(res["sales_metrics"]["three_year_savings_pct"], 77.6)


if __name__ == "__main__":
    unittest.main()
