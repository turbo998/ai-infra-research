import unittest
from experiments.enterprise_ai_gateway_five_stack_gie_kv_router_937.run import evaluate_ai_gateway_five_stack_937


class TestEnterpriseAiGatewayFiveStack937(unittest.TestCase):
    def test_gateway_gie_and_dual_gate_cache(self) -> None:
        res = evaluate_ai_gateway_five_stack_937()
        self.assertEqual(res["guide_id"], 937)
        self.assertEqual(res["h5_id"], 552)
        target = res["target_dual_tier_envoy_gie"]
        self.assertAlmostEqual(target["gie_prefix_hit_pct"], 88.2, places=1)
        self.assertEqual(target["dual_gate_entity_leak_pct"], 0.0)
        self.assertAlmostEqual(target["savings_usd_m"], 2.55, places=2)


if __name__ == "__main__":
    unittest.main()
