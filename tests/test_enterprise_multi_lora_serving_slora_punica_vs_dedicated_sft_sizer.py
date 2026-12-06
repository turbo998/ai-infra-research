import unittest
from experiments.enterprise_multi_lora_serving_slora_punica_vs_dedicated_sft_sizer.run import (
    evaluate_multi_lora_slora_sizer,
)


class TestMultiLoraSloraSizer(unittest.TestCase):
    def test_multi_lora_metrics(self) -> None:
        res = evaluate_multi_lora_slora_sizer()
        self.assertEqual(res["Guide_ID"], "#794")
        self.assertEqual(res["Workload"]["Total_200_Adapters_Pinned_DDR5_GB"], 128.0)
        opt_d = res["Architecture_Comparison"]["OptionD_SLoRA_Unified_Paging_PinnedDDR5_BGMV"]
        self.assertEqual(opt_d["Fleet_H200_GPUs"], 24)
        self.assertEqual(opt_d["GPU_Reduction_Pct"], 85.0)
        self.assertEqual(opt_d["Three_Year_Net_Savings_USD_M"], 10.71)


if __name__ == "__main__":
    unittest.main()
