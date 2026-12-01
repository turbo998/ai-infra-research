import json
import unittest
from pathlib import Path
from experiments.enterprise_e2e_rag_latency_budget_heterogeneous_cpu_l40s_h200_sizer.run import (
    build_e2e_rag_latency_budget_results,
)


class TestEnterpriseE2eRagLatencyBudgetHeterogeneousCpuL40sH200Sizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_e2e_rag_latency_budget_results()
        self.assertEqual(data["deliverable_number"], 697)

        wb = data["workload_baseline"]
        self.assertEqual(wb["naive_total_p99_ttft_ms"], 2680.0)
        self.assertEqual(wb["optimized_total_p99_ttft_ms"], 375.0)
        self.assertEqual(wb["e2e_ttft_speedup_x"], 7.15)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_homogeneous_h200_top25_unpruned"]
        sb = schemes["scheme_b_homogeneous_h200_with_top5_rerank"]
        sc = schemes["scheme_c_heterogeneous_1_2_5_l40s_h200_recommended"]

        self.assertEqual(sa["h200_gpus"], 88)
        self.assertEqual(sb["h200_gpus"], 36)
        self.assertEqual(sc["l40s_gpus"], 12)
        self.assertEqual(sc["h200_gpus"], 20)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 4177920)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_e2e_rag_latency_budget_heterogeneous_cpu_l40s_h200_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 697)

        expected_files = [
            "assets/svg/enterprise-e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer-faq-summary.svg",
            "docs/components/enterprise-e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer-faq.md",
            "docs/components/enterprise-e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer-faq.en.md",
            "docs/reports/enterprise-e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer.html",
            "docs/reports/enterprise-e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer-cards.html",
            "docs/h5/e2e-rag-latency-budget-heterogeneous-cpu-l40s-h200-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
