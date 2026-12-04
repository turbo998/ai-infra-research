import unittest
from experiments.enterprise_multiturn_mcp_agent_kv_offload_sticky_routing_sizer.run import run_model


class TestEnterpriseMultiTurnMCPAgentSizer751(unittest.TestCase):
    def test_mcp_agent_kv_offload_751(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 751)
        best = res["options"][-1]
        self.assertEqual(best["h200_gpus"], 20)
        self.assertEqual(best["tool_call_accuracy_pct"], 97.4)
        self.assertEqual(res["summary"]["hbm_slot_reduction_via_ddr5_swap_pct"], 73.5)
        self.assertEqual(res["summary"]["gpu_reduction_vs_stateless_pct"], 72.2)


if __name__ == "__main__":
    unittest.main()
