import unittest
from experiments.enterprise_quantization_bf16_fp8_w4a16_nvfp4_kv_calibration_tco_sizer.run import (
    evaluate_quantization_bf16_fp8_w4a16_nvfp4_sizer,
)


class TestEnterpriseQuantizationSizer(unittest.TestCase):
    def test_quantization_metrics(self) -> None:
        res = evaluate_quantization_bf16_fp8_w4a16_nvfp4_sizer()
        self.assertEqual(res["guide_id"], 844)
        base = res["baseline_unquantized_bf16"]
        tgt = res["target_block_scaled_fp8_and_nvfp4"]
        self.assertEqual(base["total_h200_gpus"], 128)
        self.assertEqual(tgt["block_fp8_total_h200_gpus"], 48)
        self.assertEqual(tgt["nvfp4_total_b200_gpus"], 24)
        self.assertAlmostEqual(tgt["block_fp8_three_year_savings_usd_m"], 5.76, places=2)


if __name__ == "__main__":
    unittest.main()
