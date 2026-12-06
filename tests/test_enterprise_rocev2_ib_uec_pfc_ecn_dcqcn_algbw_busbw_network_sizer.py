import unittest
from experiments.enterprise_rocev2_ib_uec_pfc_ecn_dcqcn_algbw_busbw_network_sizer.run import run_model


class TestEnterpriseRocev2IbUecNetworkSizer(unittest.TestCase):
    def test_rocev2_busbw_and_bom_savings(self) -> None:
        res = run_model()
        self.assertEqual(res["lossless_watermarks_400g"]["ecn_k_min_kb"], 150)
        self.assertEqual(res["lossless_watermarks_400g"]["pfc_x_off_kb"], 480)
        self.assertAlmostEqual(res["bandwidth_and_bom"]["tuned_roce_alltoall_busbw_gbps"], 46.4, places=1)
        self.assertAlmostEqual(res["bandwidth_and_bom"]["tuned_roce_efficiency_pct"], 92.8, places=1)
        self.assertEqual(res["bandwidth_and_bom"]["bom_savings_vs_ib_usd"], 2_680_000.0)
        self.assertEqual(res["bandwidth_and_bom"]["recovered_stranded_gpu_value_usd"], 8_820_000.0)


if __name__ == "__main__":
    unittest.main()
