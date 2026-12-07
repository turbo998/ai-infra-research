import unittest
from experiments.enterprise_vector_database_milvus_qdrant_opensearch_pgvector_billion_scale_sizer.run import (
    evaluate_enterprise_vector_database_billion_sizer,
)


class TestEnterpriseVectorDatabaseBillionSizer(unittest.TestCase):
    def test_enterprise_vector_database_billion_metrics(self) -> None:
        res = evaluate_enterprise_vector_database_billion_sizer()
        self.assertEqual(res["guide_id"], 879)
        base = res["baseline_fp32_1536d_inmemory_hnsw"]
        tgt = res["target_matryoshka_512d_bq_nvme_rescore"]
        self.assertEqual(base["cluster_ram_gb"], 9216)
        self.assertEqual(tgt["cluster_ram_gb"], 320)
        self.assertEqual(tgt["ram_reduction_pct"], 96.5)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.68, places=2)


if __name__ == "__main__":
    unittest.main()
