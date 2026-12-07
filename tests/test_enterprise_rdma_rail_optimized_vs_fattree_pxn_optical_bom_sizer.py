import unittest
from experiments.enterprise_rdma_rail_optimized_vs_fattree_pxn_optical_bom_sizer.run import (
    evaluate_rdma_rail_optimized_pxn_bom_sizer,
)


class TestEnterpriseRdmaRailOptimizedPxnSizer(unittest.TestCase):
    def test_rdma_rail_pxn_metrics(self) -> None:
        res = evaluate_rdma_rail_optimized_pxn_bom_sizer()
        self.assertEqual(res["guide_id"], 847)
        base = res["baseline_three_tier_fattree_and_oversubscribed"]
        tgt = res["target_rail_optimized_pxn_tiered_optics"]
        self.assertEqual(base["full_3tier_fattree_switch_and_dsp_bom_usd_m"], 6.40)
        self.assertEqual(tgt["rail_optimized_switch_and_optics_bom_usd_m"], 3.40)
        self.assertTrue(tgt["nccl_pxn_nvswitch_assisted_routing"])
        self.assertAlmostEqual(tgt["total_three_year_savings_usd_m"], 11.06, places=2)


if __name__ == "__main__":
    unittest.main()
