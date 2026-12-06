import unittest
from experiments.enterprise_multiregion_active_active_gtm_ptu_spillover_sovereign_dr_sizer.run import (
    evaluate_multiregion_active_active_sizer,
)


class TestEnterpriseMultiRegionActiveActiveSizer(unittest.TestCase):
    def test_multiregion_metrics(self) -> None:
        res = evaluate_multiregion_active_active_sizer()
        self.assertEqual(res["guide_id"], 817)
        dr = res["passive_2n_dr"]
        tgt = res["target_3region_active_active"]
        self.assertEqual(dr["total_h200_gpus"], 128)
        self.assertEqual(tgt["total_h200_gpus"], 76)
        self.assertEqual(sum(tgt["regional_gpus"].values()), 76)
        self.assertGreater(tgt["availability_sla_pct"], 99.99)
        self.assertLess(tgt["failover_rto_ms"], 800.0)
        self.assertAlmostEqual(tgt["three_year_savings_vs_2n_dr_usd_m"], 4.49, places=2)


if __name__ == "__main__":
    unittest.main()
