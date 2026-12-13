import unittest
from experiments.enterprise_mcp_a2a_tool_rag_obo_governance_956.run import evaluate_mcp_a2a_tool_rag_956


class TestEnterpriseMcpA2aToolRag956(unittest.TestCase):
    def test_tool_rag_schema_reduction_and_tco(self) -> None:
        res = evaluate_mcp_a2a_tool_rag_956()
        self.assertEqual(res["guide_id"], 956)
        self.assertEqual(res["h5_id"], 571)
        target = res["target_top8_tool_rag_obo"]
        self.assertAlmostEqual(target["schema_token_reduction_pct"], 92.5, places=1)
        self.assertEqual(target["optimized_h200_gpus"], 16)
        self.assertAlmostEqual(target["savings_usd_m"], 2.31, places=2)


if __name__ == "__main__":
    unittest.main()
