import json
import unittest
from pathlib import Path
from experiments.enterprise_teacher_student_slm_distillation_cascade_router_roi_sizer.run import (
    build_teacher_student_distillation_roi_results,
)


class TestEnterpriseTeacherStudentSlmDistillationCascadeRouterRoiSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_teacher_student_distillation_roi_results()
        self.assertEqual(data["deliverable_number"], 699)

        wb = data["workload_baseline"]
        self.assertEqual(wb["peak_qps"], 400.0)
        self.assertEqual(wb["capex_payback_days"], 2.66)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_100pct_teacher_fleet"]
        sb = schemes["scheme_b_zero_shot_slm_no_distillation"]
        sc = schemes["scheme_c_distilled_slm_82_18_cascade_recommended"]

        self.assertEqual(sa["deployed_gpus"], 96)
        self.assertEqual(sb["deployed_gpus"], 12)
        self.assertEqual(sc["deployed_gpus"], 24)
        self.assertEqual(sc["domain_accuracy_pct"], 94.6)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 4686148)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_teacher_student_slm_distillation_cascade_router_roi_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 699)

        expected_files = [
            "assets/svg/enterprise-teacher-student-slm-distillation-cascade-router-roi-sizer-faq-summary.svg",
            "docs/components/enterprise-teacher-student-slm-distillation-cascade-router-roi-sizer-faq.md",
            "docs/components/enterprise-teacher-student-slm-distillation-cascade-router-roi-sizer-faq.en.md",
            "docs/reports/enterprise-teacher-student-slm-distillation-cascade-router-roi-sizer.html",
            "docs/reports/enterprise-teacher-student-slm-distillation-cascade-router-roi-sizer-cards.html",
            "docs/h5/teacher-student-slm-distillation-cascade-router-roi-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
