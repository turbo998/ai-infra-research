import unittest
from experiments.enterprise_idp_document_intelligence_ocr_vlm_contract_906.run import evaluate_idp_document_906


class TestEnterpriseIdpDocument906(unittest.TestCase):
    def test_idp_funnel_and_teds(self) -> None:
        res = evaluate_idp_document_906()
        self.assertEqual(res["guide_id"], 906)
        self.assertEqual(res["h5_id"], 521)
        target = res["target_70_30_three_stage_funnel"]
        self.assertEqual(target["avg_visual_tokens_per_page"], 384)
        self.assertEqual(target["total_gpus"], 24)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 4.41, places=2)


if __name__ == "__main__":
    unittest.main()
