import unittest
from experiments.enterprise_vector_db_billion_scale_hnsw_diskann_gpu_cagra_rag_sizer.run import (
    evaluate_billion_scale_vector_db_sizer,
)


class TestBillionScaleVectorDbSizer(unittest.TestCase):
    def test_vector_db_metrics(self) -> None:
        res = evaluate_billion_scale_vector_db_sizer()
        self.assertEqual(res["Guide_ID"], "#796")
        opt_d = res["Engine_Comparison"]["OptionD_NVMe_DiskANN_Plus_2xH200_MIG_Reranker"]
        self.assertEqual(opt_d["RAM_Footprint_GB"], 192.0)
        self.assertEqual(opt_d["RAM_Compression_Ratio_vs_FP32_HNSW_x"], 35.2)
        self.assertEqual(opt_d["Total_P99_ms"], 22.8)
        self.assertEqual(opt_d["TCO_Reduction_Pct"], 83.8)


if __name__ == "__main__":
    unittest.main()
