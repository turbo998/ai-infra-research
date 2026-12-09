import unittest
from experiments.enterprise_teacher_student_distillation_cascade_router_907.run import evaluate_distillation_cascade_907


class TestEnterpriseDistillationCascade907(unittest.TestCase):
    def test_distillation_payback_and_cascade(self) -> None:
        res = evaluate_distillation_cascade_907()
        self.assertEqual(res["guide_id"], 907)
        self.assertEqual(res["h5_id"], 522)
        target = res["target_distilled_82_18_cascade"]
        self.assertAlmostEqual(target["payback_days"], 2.66, places=2)
        self.assertEqual(target["total_h200_gpus"], 24)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 5.18, places=2)


if __name__ == "__main__":
    unittest.main()
