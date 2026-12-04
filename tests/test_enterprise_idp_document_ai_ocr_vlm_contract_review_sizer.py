import unittest
from experiments.enterprise_idp_document_ai_ocr_vlm_contract_review_sizer.run import run_model


class TestEnterpriseIdpDocumentAiSizer(unittest.TestCase):
    def test_hybrid_idp_sizing_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["fleet_sizing"]["homogeneous_h200_gpus"], 48)
        self.assertEqual(res["fleet_sizing"]["hybrid_l40s_gpus"], 8)
        self.assertEqual(res["fleet_sizing"]["hybrid_total_h200_gpus"], 16)
        self.assertAlmostEqual(res["fleet_sizing"]["h200_reduction_pct"], 66.7, places=1)
        self.assertGreaterEqual(res["quality_metrics"]["hybrid_vlm_table_f1_pct"], 96.8)
        self.assertGreater(res["tco_3yr"]["savings_vs_cloud_usd"], 6_000_000)


if __name__ == "__main__":
    unittest.main()
