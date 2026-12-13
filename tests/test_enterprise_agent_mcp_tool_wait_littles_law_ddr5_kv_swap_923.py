import unittest
from experiments.enterprise_agent_mcp_tool_wait_littles_law_ddr5_kv_swap_923.run import evaluate_agent_tool_wait_kv_swap_923


class TestEnterpriseAgentToolWaitKvSwap923(unittest.TestCase):
    def test_agent_tool_wait_swap_metrics(self) -> None:
        res = evaluate_agent_tool_wait_kv_swap_923()
        self.assertEqual(res["guide_id"], 923)
        self.assertEqual(res["h5_id"], 538)
        target = res["target_eos_tool_ddr5_swap"]
        self.assertEqual(target["active_hbm_slots"], 415)
        self.assertEqual(target["resume_p99_ttft_ms"], 180.0)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 3.74, places=2)


if __name__ == "__main__":
    unittest.main()
