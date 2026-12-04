import unittest
from experiments.enterprise_production_rag_diskann_reranker_cacheblend_kv_sizer.run import run_model


class TestEnterpriseProductionRAGCacheBlendSizer759(unittest.TestCase):
    def test_production_rag_cacheblend_759(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 759)
        best = res["options"][-1]
        self.assertEqual(best["vector_ram_gb"], 192)
        self.assertEqual(best["h200_gpus"], 16)
        self.assertEqual(res["summary"]["vector_ram_reduction_pct"], 94.0)
        self.assertEqual(res["summary"]["three_year_savings_vs_cloud_pct"], 78.2)


if __name__ == "__main__":
    unittest.main()
