import unittest
from experiments.enterprise_computer_use_gui_browser_agent_a11y_som_vlm_sizer.run import run_model


class TestEnterpriseComputerUseGuiAgentSizer(unittest.TestCase):
    def test_gui_agent_a11y_som_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["quality_and_latency"]["hybrid_a11y_som_12step_success_pct"], 95.6, places=1)
        self.assertEqual(res["fleet_and_tco"]["full_vlm_h200_gpus"], 64)
        self.assertEqual(res["fleet_and_tco"]["hybrid_l40s_gpus"], 4)
        self.assertEqual(res["fleet_and_tco"]["hybrid_total_h200_gpus"], 16)
        self.assertEqual(res["fleet_and_tco"]["h200_reduction_pct"], 75.0)
        self.assertEqual(res["fleet_and_tco"]["savings_vs_cloud_usd"], 5_232_000.0)


if __name__ == "__main__":
    unittest.main()
