import unittest
from experiments.enterprise_ai_gateway_apim_litellm_kong_envoy_higress_sizer.run import run_model


class TestEnterpriseAiGatewaySizer(unittest.TestCase):
    def test_gateway_semantic_cache_and_kv_routing_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["gateway_efficiency"]["jitter_reduction_pct"], 95.7, places=1)
        self.assertAlmostEqual(res["gateway_efficiency"]["prefix_hit_gain_pts"], 31.4, places=1)
        self.assertEqual(res["fleet_and_tco"]["naive_backend_h200_gpus"], 64)
        self.assertEqual(res["fleet_and_tco"]["recommended_backend_h200_gpus"], 32)
        self.assertEqual(res["fleet_and_tco"]["net_3yr_savings_usd"], 2_487_000.0)


if __name__ == "__main__":
    unittest.main()
