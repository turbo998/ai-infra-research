import unittest
from experiments.enterprise_structured_outputs_xgrammar_mcp_tool_pruning_926.run import evaluate_structured_outputs_mcp_pruning_926


class TestEnterpriseStructuredOutputsMcpPruning926(unittest.TestCase):
    def test_xgrammar_and_mcp_pruning_metrics(self) -> None:
        res = evaluate_structured_outputs_mcp_pruning_926()
        self.assertEqual(res["guide_id"], 926)
        self.assertEqual(res["h5_id"], 541)
        target = res["target_top6_pruning_and_xgrammar"]
        self.assertEqual(target["pruned_tool_schema_tokens"], 900)
        self.assertEqual(target["json_schema_retry_rate_pct"], 0.0)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 3.36, places=2)


if __name__ == "__main__":
    unittest.main()
