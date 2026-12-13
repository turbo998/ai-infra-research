import unittest
from experiments.enterprise_document_ocr_vlm_complexity_routing_968.run import evaluate_document_ocr_complexity_routing_968


class TestEnterpriseDocumentOcrComplexityRouting968(unittest.TestCase):
    def test_page_complexity_router_teds_and_tco(self) -> None:
        res = evaluate_document_ocr_complexity_routing_968()
        self.assertEqual(res["guide_id"], 968)
        self.assertEqual(res["h5_id"], 583)
        target = res["target_page_complexity_router"]
        self.assertAlmostEqual(target["table_teds_accuracy_pct"], 96.8, places=1)
        self.assertEqual(target["vlm_l40s_gpus"], 8)
        self.assertAlmostEqual(target["savings_vs_all_vlm_usd_m"], 2.02, places=2)


if __name__ == "__main__":
    unittest.main()
