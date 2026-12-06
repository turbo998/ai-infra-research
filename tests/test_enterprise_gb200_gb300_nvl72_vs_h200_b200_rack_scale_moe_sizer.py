import unittest
from experiments.enterprise_gb200_gb300_nvl72_vs_h200_b200_rack_scale_moe_sizer.run import run_model


class TestEnterpriseGb200Nvl72VsH200MoeSizer(unittest.TestCase):
    def test_nvl72_moe_throughput_and_tco(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["performance_comparison"]["throughput_multiplier_vs_h200"], 4.57, places=2)
        self.assertAlmostEqual(res["performance_comparison"]["gb200_nvl72_p99_itl_ms"], 6.8, places=1)
        self.assertEqual(res["fleet_and_tco"]["h200_gpus"], 128)
        self.assertEqual(res["fleet_and_tco"]["gb200_active_gpus"], 36)
        self.assertEqual(res["fleet_and_tco"]["savings_vs_h200_usd"], 6_120_000.0)


if __name__ == "__main__":
    unittest.main()
