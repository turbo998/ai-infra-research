import unittest
from experiments.enterprise_healthcare_ambient_scribe_fhir_icd10_dragon_sizer.run import run_model


class TestEnterpriseHealthcareAmbientScribeSizer(unittest.TestCase):
    def test_healthcare_scribe_tco_and_icd10(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 713)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["unverified_code_hallucination_pct"], 0.0)
        self.assertEqual(hybrid["icd10_cpt_coding_f1_pct"], 96.4)
        self.assertEqual(res["sizing_metrics"]["pajama_time_reduction_pct"], 78.5)
        self.assertEqual(res["sizing_metrics"]["three_year_savings_pct"], 89.0)


if __name__ == "__main__":
    unittest.main()
