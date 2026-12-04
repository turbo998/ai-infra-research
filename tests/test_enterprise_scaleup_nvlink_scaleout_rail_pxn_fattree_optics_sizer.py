import unittest
from experiments.enterprise_scaleup_nvlink_scaleout_rail_pxn_fattree_optics_sizer.run import run_model


class TestEnterpriseScaleUpScaleOutRailPXNOptics748(unittest.TestCase):
    def test_rail_pxn_optics_sizer_748(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 748)
        self.assertEqual(res["summary"]["pxn_cross_spine_reduction_pct"], 78.4)
        self.assertEqual(res["summary"]["bom_savings_1to1_hybrid_vs_all_dsp_usd"], 1_602_000)
        self.assertEqual(res["summary"]["bom_savings_1to1_hybrid_vs_all_dsp_pct"], 41.7)
        self.assertEqual(res["fabrics"][2]["alltoall_busbw_gbps"], 47.8)


if __name__ == "__main__":
    unittest.main()
