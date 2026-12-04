import unittest
from experiments.enterprise_distillation_flywheel_cascade_router_roi_sizer.run import run_model


class TestEnterpriseDistillationCascadeSizer763(unittest.TestCase):
    def test_distillation_cascade_763(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 763)
        best = res["options"][-1]
        self.assertEqual(best["h200_gpus"], 24)
        self.assertEqual(best["task_accuracy_pct"], 94.6)
        self.assertEqual(res["summary"]["gpu_reduction_vs_pure_frontier_pct"], 72.7)
        self.assertEqual(res["summary"]["distillation_payback_days"], 3.10)


if __name__ == "__main__":
    unittest.main()
