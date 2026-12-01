import unittest
from experiments.enterprise_financial_aml_kyc_fraud_sar_agent_sr117_sizer.run import run_model


class TestEnterpriseFinancialAmlKycFraudSarSizer(unittest.TestCase):
    def test_dual_path_aml_metrics(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 712)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["inline_payment_p99_ms"], 7.8)
        self.assertEqual(hybrid["ungrounded_citation_rate_pct"], 0.0)
        self.assertEqual(res["dual_path_metrics"]["analyst_time_reduction_pct"], 86.9)
        self.assertEqual(res["dual_path_metrics"]["three_year_savings_pct"], 74.2)


if __name__ == "__main__":
    unittest.main()
