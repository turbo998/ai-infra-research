import unittest
from experiments.enterprise_cloud_ptu_paygo_spillover_aks_hybrid_burst_finops_sizer.run import (
    evaluate_cloud_ptu_paygo_aks_spillover_sizer,
)


class TestEnterpriseCloudPtuPaygoSpilloverSizer(unittest.TestCase):
    def test_cloud_ptu_paygo_spillover_metrics(self) -> None:
        res = evaluate_cloud_ptu_paygo_aks_spillover_sizer()
        self.assertEqual(res["guide_id"], 848)
        base = res["baseline_100pct_peak_reserved_or_pure_paygo"]
        tgt = res["target_p80_base_plus_p20_paygo_spillover"]
        self.assertEqual(base["peak_100pct_reserved_h200_gpus"], 64)
        self.assertEqual(tgt["base_h200_gpus"], 24)
        self.assertEqual(tgt["http_429_rate_limit_error_pct"], 0.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_vs_peak_reserved_usd_m"], 2.63, places=2)


if __name__ == "__main__":
    unittest.main()
