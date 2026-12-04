import unittest
from experiments.enterprise_multicloud_ptu_mu_k8s_gateway_failover_2026_radar_sizer.run import run_model


class TestEnterpriseMultiCloudPTUGatewayFailover749(unittest.TestCase):
    def test_multicloud_ptu_gateway_failover_749(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 749)
        self.assertEqual(res["summary"]["ptus_equivalent_per_tuned_h200"], 36.2)
        self.assertEqual(res["summary"]["three_year_savings_vs_peak_ptu_usd"], 8_142_000)
        self.assertEqual(res["summary"]["three_year_savings_vs_peak_ptu_pct"], 74.8)
        self.assertEqual(res["architectures"][-1]["failover_rto_s"], 0.85)


if __name__ == "__main__":
    unittest.main()
