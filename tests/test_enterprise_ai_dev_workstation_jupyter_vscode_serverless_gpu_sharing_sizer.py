import unittest
from experiments.enterprise_ai_dev_workstation_jupyter_vscode_serverless_gpu_sharing_sizer.run import (
    evaluate_enterprise_ai_dev_workstation_sizer,
)


class TestEnterpriseAiDevWorkstationSizer(unittest.TestCase):
    def test_enterprise_ai_dev_workstation_metrics(self) -> None:
        res = evaluate_enterprise_ai_dev_workstation_sizer()
        self.assertEqual(res["guide_id"], 884)
        base = res["baseline_stateful_gpu_bound_notebook_pods"]
        tgt = res["target_cpu_ide_plus_serverless_function_gpu_pool"]
        self.assertEqual(base["allocated_h200_gpus"], 80)
        self.assertEqual(tgt["total_gpus"], 20)
        self.assertEqual(tgt["average_gpu_sm_utilization_pct"], 78.4)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 4.70, places=2)


if __name__ == "__main__":
    unittest.main()
