import unittest
from experiments.enterprise_pharma_clinical_trial_omop_ectd_21cfr11_sizer.run import run_model


class TestEnterprisePharmaClinicalTrialEctdSizer(unittest.TestCase):
    def test_pharma_ectd_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 724)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["tlf_table_number_discrepancy_pct"], 0.0)
        self.assertEqual(res["pharma_metrics"]["csr_time_reduction_pct"], 88.8)
        self.assertEqual(res["pharma_metrics"]["three_year_savings_pct"], 77.1)


if __name__ == "__main__":
    unittest.main()
