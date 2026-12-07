import unittest
from experiments.enterprise_agentic_mcp_tool_wait_littles_law_ddr5_kv_swap_sizer.run import (
    evaluate_agentic_mcp_tool_wait_kv_swap_sizer,
)


class TestEnterpriseAgenticMcpToolWaitSizer(unittest.TestCase):
    def test_agentic_mcp_tool_wait_metrics(self) -> None:
        res = evaluate_agentic_mcp_tool_wait_kv_swap_sizer()
        self.assertEqual(res["guide_id"], 852)
        base = res["baseline_pin_hbm_during_tool_wait"]
        tgt = res["target_eos_tool_ddr5_swap_sticky"]
        self.assertEqual(base["total_h200_gpus"], 72)
        self.assertEqual(tgt["total_h200_gpus"], 20)
        self.assertEqual(base["littles_law_active_hbm_sessions"], 1525)
        self.assertEqual(tgt["littles_law_active_hbm_sessions"], 415)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.74, places=2)


if __name__ == "__main__":
    unittest.main()
