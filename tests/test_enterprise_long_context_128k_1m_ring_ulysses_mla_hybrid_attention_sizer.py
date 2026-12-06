import unittest
from experiments.enterprise_long_context_128k_1m_ring_ulysses_mla_hybrid_attention_sizer.run import (
    evaluate_long_context_usp_mla_sizer,
)


class TestLongContextUspMlaSizer(unittest.TestCase):
    def test_long_context_usp_metrics(self) -> None:
        res = evaluate_long_context_usp_mla_sizer()
        self.assertEqual(res["Guide_ID"], "#792")
        self.assertEqual(res["Single_Request_256K_KV_Cache_GB"]["MLA_Compression_Ratio_vs_GQA_FP16"], 9.1)
        opt_d = res["Context_Parallelism_CP16_Comparison"]["OptionD_MLA_2D_USP_Ulysses8_x_ZigZagRing2"]
        self.assertEqual(opt_d["P99_TTFT_ms"], 1120)
        self.assertEqual(opt_d["Fleet_H200_GPUs"], 64)
        self.assertEqual(opt_d["Three_Year_Savings_USD_M"], 10.08)


if __name__ == "__main__":
    unittest.main()
