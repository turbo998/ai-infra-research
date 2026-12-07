import unittest
from experiments.enterprise_rag_platform_azure_ai_search_bedrock_vs_milvus_cacheblend_sizer.run import (
    evaluate_enterprise_rag_platform_sizer,
)


class TestEnterpriseRagPlatformSizer(unittest.TestCase):
    def test_enterprise_rag_platform_metrics(self) -> None:
        res = evaluate_enterprise_rag_platform_sizer()
        self.assertEqual(res["guide_id"], 858)
        base = res["baseline_inmemory_hnsw_uncached_llm"]
        tgt = res["target_diskann_reranker_cacheblend_acl"]
        self.assertEqual(base["llm_h200_gpus"], 64)
        self.assertEqual(tgt["llm_h200_gpus"], 16)
        self.assertEqual(tgt["answer_f1_pct"], 94.2)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.36, places=2)


if __name__ == "__main__":
    unittest.main()
