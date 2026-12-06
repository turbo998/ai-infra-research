import unittest
from experiments.enterprise_data_flywheel_synthetic_distillation_domain_slm_tco_sizer.run import (
    evaluate_data_flywheel_sizer,
)


class TestEnterpriseDataFlywheelSizer(unittest.TestCase):
    def test_data_flywheel_metrics(self) -> None:
        res = evaluate_data_flywheel_sizer()
        self.assertEqual(res["guide_id"], 818)
        base = res["baseline_frontier_only"]
        tgt = res["target_closed_loop_flywheel"]
        self.assertEqual(base["total_h200_gpus"], 112)
        self.assertEqual(tgt["total_h200_gpus"], 28)
        self.assertEqual(tgt["slm_14b_h200_gpus"] + tgt["teacher_671b_h200_gpus"], 28)
        self.assertGreater(tgt["domain_accuracy_pct"], base["domain_accuracy_pct"])
        self.assertAlmostEqual(tgt["three_year_savings_usd_m"], 6.12, places=2)


if __name__ == "__main__":
    unittest.main()
