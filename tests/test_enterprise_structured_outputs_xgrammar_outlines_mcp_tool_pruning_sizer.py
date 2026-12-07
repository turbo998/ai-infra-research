import unittest
from experiments.enterprise_structured_outputs_xgrammar_outlines_mcp_tool_pruning_sizer.run import (
    evaluate_enterprise_structured_outputs_mcp_sizer,
)


class TestEnterpriseStructuredOutputsMcpSizer(unittest.TestCase):
    def test_enterprise_structured_outputs_mcp_metrics(self) -> None:
        res = evaluate_enterprise_structured_outputs_mcp_sizer()
        self.assertEqual(res["guide_id"], 877)
        base = res["baseline_200tool_stuffing_unconstrained_retry"]
        tgt = res["target_l40s_top6_tool_pruning_plus_xgrammar"]
        self.assertEqual(base["h200_gpus"], 64)
        self.assertEqual(tgt["total_gpus"], 20)
        self.assertEqual(tgt["tool_selection_accuracy_pct"], 96.2)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.36, places=2)


if __name__ == "__main__":
    unittest.main()
