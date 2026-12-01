import json
import unittest
from pathlib import Path
from experiments.enterprise_milestone_695_global_multiregion_ai_routing_residency_ptu_aks_sizer.run import (
    build_global_multiregion_ai_routing_results,
)


class TestEnterpriseMilestone695GlobalMultiregionAiRoutingResidencyPtuAksSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_global_multiregion_ai_routing_results()
        self.assertEqual(data["deliverable_number"], 695)

        wb = data["workload_baseline"]
        self.assertEqual(wb["sum_of_regional_peaks_qps"], 380.0)
        self.assertEqual(wb["simultaneous_global_peak_qps"], 215.0)
        self.assertEqual(wb["follow_the_sun_multiplexing_factor_x"], 1.77)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_isolated_regional_silos"]
        sb = schemes["scheme_b_naive_global_pool_cold_failover"]
        sc = schemes["scheme_c_datazone_split_follow_the_sun_warm_manifest_recommended"]

        self.assertEqual(sa["deployed_gpus"], 96)
        self.assertEqual(sb["deployed_gpus"], 64)
        self.assertEqual(sc["deployed_gpus"], 52)
        self.assertEqual(sc["gdpr_residency_violation_pct"], 0.0)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 2870736)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_milestone_695_global_multiregion_ai_routing_residency_ptu_aks_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 695)

        expected_files = [
            "assets/svg/enterprise-milestone-695-global-multiregion-ai-routing-residency-ptu-aks-sizer-faq-summary.svg",
            "docs/components/enterprise-milestone-695-global-multiregion-ai-routing-residency-ptu-aks-sizer-faq.md",
            "docs/components/enterprise-milestone-695-global-multiregion-ai-routing-residency-ptu-aks-sizer-faq.en.md",
            "docs/reports/enterprise-milestone-695-global-multiregion-ai-routing-residency-ptu-aks-sizer.html",
            "docs/reports/enterprise-milestone-695-global-multiregion-ai-routing-residency-ptu-aks-sizer-cards.html",
            "docs/h5/milestone-695-global-multiregion-ai-routing-residency-ptu-aks-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
