import unittest
from experiments.enterprise_zero_ttft_guardrails_sidecar_pii_tokenization_sizer.run import run_model


class TestEnterpriseZeroTTFTGuardrailsSizer762(unittest.TestCase):
    def test_zero_ttft_guardrails_762(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 762)
        best = res["options"][-1]
        self.assertEqual(best["added_ttft_ms"], 2.2)
        self.assertEqual(best["interception_rate_pct"], 99.4)
        self.assertEqual(res["summary"]["three_year_savings_vs_cloud_pct"], 84.6)


if __name__ == "__main__":
    unittest.main()
