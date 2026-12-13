import unittest
from experiments.enterprise_ai_gateway_apim_envoy_gie_litellm_kong_higress_917.run import evaluate_ai_gateway_selection_917


class TestEnterpriseAiGatewaySelection917(unittest.TestCase):
    def test_ai_gateway_metrics(self) -> None:
        res = evaluate_ai_gateway_selection_917()
        self.assertEqual(res["guide_id"], 917)
        self.assertEqual(res["h5_id"], 532)
        target = res["target_envoy_gie_apim_gateway"]
        self.assertEqual(target["prefix_cache_hit_rate_pct"], 88.2)
        self.assertEqual(target["semantic_cache_false_positive_pct"], 0.0)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 2.55, places=2)


if __name__ == "__main__":
    unittest.main()
