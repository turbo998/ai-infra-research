import unittest
from experiments.enterprise_ai_gateway_gie_kv_aware_router_semantic_cache_token_ratelimit_sizer.run import (
    evaluate_ai_gateway_gie_kv_router_sizer,
)


class TestEnterpriseAiGatewayGieKvRouterSizer(unittest.TestCase):
    def test_ai_gateway_gie_metrics(self) -> None:
        res = evaluate_ai_gateway_gie_kv_router_sizer()
        self.assertEqual(res["guide_id"], 853)
        base = res["baseline_naive_round_robin_proxy"]
        tgt = res["target_envoy_gie_apim_gateway_stack"]
        self.assertEqual(base["backend_h200_gpus"], 64)
        self.assertEqual(tgt["backend_h200_gpus"], 28)
        self.assertEqual(tgt["semantic_cache_poisoning_pct"], 0.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 2.55, places=2)


if __name__ == "__main__":
    unittest.main()
