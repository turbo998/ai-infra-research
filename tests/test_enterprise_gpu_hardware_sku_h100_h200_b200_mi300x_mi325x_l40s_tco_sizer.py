import unittest
from experiments.enterprise_gpu_hardware_sku_h100_h200_b200_mi300x_mi325x_l40s_tco_sizer.run import (
    evaluate_gpu_hardware_sku_tco_sizer,
)


class TestGpuHardwareSkuTcoSizer(unittest.TestCase):
    def test_sku_tco_and_goodput(self) -> None:
        res = evaluate_gpu_hardware_sku_tco_sizer()
        self.assertEqual(res["Guide_ID"], "#811")
        h200 = res["SKU_Comparison"]["H200_SXM_141GB_HBM3e"]
        mi325x = res["SKU_Comparison"]["AMD_MI325X_256GB_HBM3e"]
        b200 = res["SKU_Comparison"]["Blackwell_B200_192GB_NVFP4"]
        self.assertEqual(h200["Savings_vs_H100_Pct"], 36.5)
        self.assertEqual(mi325x["Savings_vs_H100_Pct"], 53.5)
        self.assertEqual(b200["Savings_vs_H100_Pct"], 72.4)
        self.assertEqual(b200["Cost_Per_1M_Tokens_USD"], 0.019)


if __name__ == "__main__":
    unittest.main()
