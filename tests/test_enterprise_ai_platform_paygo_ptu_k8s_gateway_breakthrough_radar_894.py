import unittest
from experiments.enterprise_ai_platform_paygo_ptu_k8s_gateway_breakthrough_radar_894.run import evaluate_ai_platform_radar_894


class TestEnterpriseAiPlatformRadar894(unittest.TestCase):
    def test_platform_tco_and_gateway_metrics(self) -> None:
        res = evaluate_ai_platform_radar_894()
        self.assertEqual(res["guide_id"], 894)
        self.assertEqual(res["h5_id"], 509)
        target = res["target_p80_k8s_p20_burst_envoy_gie"]
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 3.86, places=2)
        self.assertEqual(target["http_429_rate_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
