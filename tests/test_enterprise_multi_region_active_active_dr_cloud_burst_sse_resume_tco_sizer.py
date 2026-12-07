import unittest
from experiments.enterprise_multi_region_active_active_dr_cloud_burst_sse_resume_tco_sizer.run import (
    evaluate_enterprise_multi_region_dr_sizer,
)


class TestEnterpriseMultiRegionDrSizer(unittest.TestCase):
    def test_enterprise_multi_region_dr_metrics(self) -> None:
        res = evaluate_enterprise_multi_region_dr_sizer()
        self.assertEqual(res["guide_id"], 869)
        base = res["baseline_one_to_one_passive_hot_standby"]
        tgt = res["target_60_60_active_active_plus_paygo_burst"]
        self.assertEqual(base["total_h200_gpus"], 128)
        self.assertEqual(tgt["total_h200_gpus"], 72)
        self.assertEqual(tgt["rto_seconds"], 1.4)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.84, places=2)


if __name__ == "__main__":
    unittest.main()
