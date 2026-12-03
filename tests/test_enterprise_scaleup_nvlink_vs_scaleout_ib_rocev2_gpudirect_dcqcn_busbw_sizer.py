import unittest
from experiments.enterprise_scaleup_nvlink_vs_scaleout_ib_rocev2_gpudirect_dcqcn_busbw_sizer.run import run_model


class TestEnterpriseScaleupNvlinkVsScaleoutIbRocev2Sizer(unittest.TestCase):
    def test_fabric_busbw_and_watermarks(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 742)
        best = res["platforms"][-1]
        self.assertEqual(best["per_nic_gpudirect_busbw_gbs"], 47.6)
        self.assertEqual(best["alltoall_512gpu_busbw_gbs"], 45.1)
        self.assertEqual(res["fabric_metrics"]["capex_savings_vs_ib_pct"], 44.2)
        self.assertLess(res["fabric_metrics"]["ecn_kmax_kb"], res["fabric_metrics"]["pfc_xoff_kb"])


if __name__ == "__main__":
    unittest.main()
