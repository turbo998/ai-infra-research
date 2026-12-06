import unittest
from experiments.enterprise_gpu_capacity_three_watermarks_tp_pp_dp_ep_little_law_sizer.run import (
    evaluate_three_watermark_gpu_sizer,
)


class TestThreeWatermarkGpuSizer(unittest.TestCase):
    def test_three_watermarks_and_parallelism(self) -> None:
        res = evaluate_three_watermark_gpu_sizer()
        self.assertEqual(res["Guide_ID"], "#801")
        self.assertEqual(res["Workload_671B_MoE"]["In_Flight_Concurrent_Requests"], 3825)
        wm = res["Three_Watermarks_H200_GPUs"]
        self.assertEqual(wm["Final_Sized_GPUs"], 48)
        gold = res["Parallelism_Comparison_671B"]["GoldenPatternD_16P32D_AttentionDP16_ExpertEP16"]
        self.assertEqual(gold["P99_TPOT_ms"], 12.4)
        self.assertEqual(gold["Savings_vs_CrossNode_TP_USD_M"], 3.78)


if __name__ == "__main__":
    unittest.main()
