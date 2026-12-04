import unittest
from experiments.enterprise_multiregion_sovereign_ai_gdpr_pipl_gateway_sizer.run import run_model


class TestEnterpriseMultiRegionSovereignAiSizer(unittest.TestCase):
    def test_sovereign_edge_and_follow_the_sun_sizing(self) -> None:
        res = run_model()
        self.assertEqual(res["compliance_and_latency"]["cross_border_raw_pii_egress_pct"], 0.0)
        self.assertEqual(res["fleet_and_tco"]["silo_total_h200_gpus"], 168)
        self.assertEqual(res["fleet_and_tco"]["recommended_total_h200_gpus"], 80)
        self.assertAlmostEqual(res["fleet_and_tco"]["h200_reduction_pct"], 52.4, places=1)
        self.assertEqual(res["fleet_and_tco"]["net_3yr_savings_usd"], 6_930_000.0)


if __name__ == "__main__":
    unittest.main()
