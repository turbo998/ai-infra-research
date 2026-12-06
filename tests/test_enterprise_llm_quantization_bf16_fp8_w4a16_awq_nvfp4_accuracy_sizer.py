import unittest
from experiments.enterprise_llm_quantization_bf16_fp8_w4a16_awq_nvfp4_accuracy_sizer.run import (
    evaluate_quantization_accuracy_hardware_sizer,
)


class TestQuantizationAccuracyHardwareSizer(unittest.TestCase):
    def test_quantization_crossover_and_tco(self) -> None:
        res = evaluate_quantization_accuracy_hardware_sizer()
        self.assertEqual(res["Guide_ID"], "#797")
        self.assertEqual(res["Workload"]["Hopper_W4A16_vs_FP8_Crossover_Batch"], 28)
        w4 = res["Quantization_Comparison"]["OptionB_W4A16_AWQ_Marlin_H200"]
        fp8 = res["Quantization_Comparison"]["OptionC_BlockScaled_W8A8_FP8_H200"]
        nv4 = res["Quantization_Comparison"]["OptionD_Native_W4A4_NVFP4_B200"]
        self.assertLess(w4["Decode_ITL_B8_ms"], fp8["Decode_ITL_B8_ms"])
        self.assertLess(fp8["Decode_ITL_B96_ms"], w4["Decode_ITL_B96_ms"])
        self.assertEqual(nv4["Savings_vs_BF16_Pct"], 81.9)


if __name__ == "__main__":
    unittest.main()
