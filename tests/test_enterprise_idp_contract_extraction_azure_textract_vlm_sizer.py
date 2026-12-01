import unittest
from experiments.enterprise_idp_contract_extraction_azure_textract_vlm_sizer.run import run_model


class TestEnterpriseIdpContractExtractionSizer(unittest.TestCase):
    def test_idp_tco_and_accuracy(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 709)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["complex_table_f1_pct"], 96.8)
        self.assertEqual(hybrid["arithmetic_hallucination_pct"], 0.0)
        self.assertEqual(res["gpu_sizing"]["vlm_tier_h200_gpus"], 12)
        self.assertEqual(res["gpu_sizing"]["three_year_savings_pct"], 78.4)


if __name__ == "__main__":
    unittest.main()
