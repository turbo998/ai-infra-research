import unittest
from experiments.enterprise_browser_computer_use_gui_agent_som_vlm_sandbox_sizer.run import (
    evaluate_gui_agent_sizer,
)


class TestEnterpriseGuiAgentSizer(unittest.TestCase):
    def test_gui_agent_metrics(self) -> None:
        res = evaluate_gui_agent_sizer()
        self.assertEqual(res["guide_id"], 821)
        base = res["baseline_4k_pixel"]
        tgt = res["target_axtree_som_batched"]
        self.assertEqual(base["total_h200_gpus"], 128)
        self.assertEqual(tgt["total_h200_gpus"], 24)
        self.assertGreater(tgt["click_accuracy_pct"], 99.0)
        self.assertGreater(tgt["task_completion_pct"], 85.0)
        self.assertAlmostEqual(tgt["three_year_savings_usd_m"], 7.49, places=2)


if __name__ == "__main__":
    unittest.main()
