import json
import unittest
from pathlib import Path
from experiments.enterprise_multimodel_gpu_consolidation_sleep_wake_mig_mps_sizer.run import (
    build_multimodel_consolidation_results,
)


class TestEnterpriseMultimodelGpuConsolidationSleepWakeMigMpsSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_multimodel_consolidation_results()
        self.assertEqual(data["deliverable_number"], 694)

        wb = data["workload_baseline"]
        self.assertEqual(wb["total_models_in_portfolio"], 18)
        self.assertEqual(wb["sleep_level1_wakeup_ms"], 650.0)
        self.assertEqual(wb["wakeup_speedup_vs_k8s_x"], 223.1)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_dedicated_gpu_silos"]
        sb = schemes["scheme_b_naive_k8s_scale_to_zero_and_mps"]
        sc = schemes["scheme_c_three_tier_mig_hot_sleepwake_recommended"]

        self.assertEqual(sa["deployed_gpus"], 64)
        self.assertEqual(sb["deployed_gpus"], 36)
        self.assertEqual(sc["deployed_gpus"], 24)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 2609760)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_multimodel_gpu_consolidation_sleep_wake_mig_mps_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 694)

        expected_files = [
            "assets/svg/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-faq-summary.svg",
            "docs/components/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-faq.md",
            "docs/components/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-faq.en.md",
            "docs/reports/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer.html",
            "docs/reports/enterprise-multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-cards.html",
            "docs/h5/multimodel-gpu-consolidation-sleep-wake-mig-mps-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
