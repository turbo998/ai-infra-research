import unittest
from experiments.enterprise_insurance_underwriting_claims_adjudication_vlm_glm_sizer.run import run_model


class TestEnterpriseInsuranceUnderwritingClaimsSizer(unittest.TestCase):
    def test_insurance_claims_stp_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 721)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["overpayment_exclusion_error_pct"], 0.0)
        self.assertEqual(hybrid["straight_through_processing_pct"], 74.5)
        self.assertEqual(res["claims_metrics"]["three_year_savings_pct"], 76.8)


if __name__ == "__main__":
    unittest.main()
