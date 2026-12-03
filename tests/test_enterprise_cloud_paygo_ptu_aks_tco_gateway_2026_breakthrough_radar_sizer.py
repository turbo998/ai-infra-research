import unittest
from experiments.enterprise_cloud_paygo_ptu_aks_tco_gateway_2026_breakthrough_radar_sizer.run import run_model


class TestEnterpriseCloudPaygoPtuAksTcoRadarSizer(unittest.TestCase):
    def test_tco_crossovers_and_gateway(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 744)
        best = res["platforms"][-1]
        self.assertEqual(best["prefix_cache_hit_pct"], 91.8)
        self.assertEqual(best["all_in_cost_per_1m_tokens_usd"], 0.72)
        self.assertEqual(res["platform_metrics"]["three_year_savings_vs_peak_ptu_pct"], 75.7)
        self.assertEqual(res["platform_metrics"]["tracked_2026_breakthroughs_count"], 7)


if __name__ == "__main__":
    unittest.main()
