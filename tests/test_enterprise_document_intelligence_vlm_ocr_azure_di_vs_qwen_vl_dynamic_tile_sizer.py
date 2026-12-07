import unittest
from experiments.enterprise_document_intelligence_vlm_ocr_azure_di_vs_qwen_vl_dynamic_tile_sizer.run import (
    evaluate_enterprise_document_intelligence_vlm_ocr_sizer,
)


class TestEnterpriseDocumentIntelligenceVlmOcrSizer(unittest.TestCase):
    def test_enterprise_document_intelligence_metrics(self) -> None:
        res = evaluate_enterprise_document_intelligence_vlm_ocr_sizer()
        self.assertEqual(res["guide_id"], 861)
        base = res["baseline_monolithic_full_page_vlm"]
        tgt = res["target_two_stage_layout_l40s_plus_dynamic_vlm_h200"]
        self.assertEqual(base["h200_gpus"], 80)
        self.assertEqual(tgt["total_gpus"], 24)
        self.assertEqual(tgt["table_teds_accuracy_pct"], 96.8)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 4.41, places=2)


if __name__ == "__main__":
    unittest.main()
