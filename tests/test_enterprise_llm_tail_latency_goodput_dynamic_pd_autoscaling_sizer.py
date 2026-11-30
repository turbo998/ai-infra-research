import json
import unittest
from pathlib import Path
from experiments.enterprise_llm_tail_latency_goodput_dynamic_pd_autoscaling_sizer.run import (
    build_tail_latency_goodput_results,
)


class TestEnterpriseLlmTailLatencyGoodputDynamicPdAutoscalingSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_tail_latency_goodput_results()
        self.assertEqual(data["deliverable_number"], 688)

        # Verify workload baseline & Kingman heavy-tail parameters
        wb = data["workload_baseline"]
        self.assertEqual(wb["peak_qps"], 220.0)
        self.assertEqual(wb["prompt_length_cv_squared_cs2"], 6.8)
        self.assertEqual(wb["sla_p99_ttft_ms"], 500.0)
        self.assertEqual(wb["sla_p99_tpot_ms"], 20.0)

        # Verify 5 tail-latency pathologies reduction >= 95%
        for p in data["six_tail_latency_pathologies"]:
            self.assertGreaterEqual(p["reduction_pct"], 95.0)

        # Verify 3 schemes comparison & headline deltas
        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_colocated_chunked_prefill_baseline"]
        sb = schemes["scheme_b_static_pd_unbucketed"]
        sc = schemes["scheme_c_length_bucketed_elastic_pd_recommended"]

        self.assertEqual(sa["deployed_gpus"], 64)
        self.assertEqual(sa["sla_compliant_brute_force_gpus"], 92)
        self.assertEqual(sb["deployed_gpus"], 56)
        self.assertEqual(sc["deployed_gpus"], 44)
        self.assertEqual(sc["p99_ttft_ms"], 360.0)
        self.assertEqual(sc["p99_tpot_ms"], 13.4)
        self.assertEqual(sc["sla_goodput_pct"], 99.6)
        self.assertEqual(sc["three_year_savings_vs_bruteforce_colocated_usd"], 3027264)

        # Verify JSON artifact and all deliverables exist
        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_llm_tail_latency_goodput_dynamic_pd_autoscaling_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 688)

        expected_files = [
            "assets/svg/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-faq-summary.svg",
            "docs/components/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-faq.md",
            "docs/components/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-faq.en.md",
            "docs/reports/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer.html",
            "docs/reports/enterprise-llm-tail-latency-goodput-dynamic-pd-autoscaling-sizer-cards.html",
            "docs/h5/tail-latency-goodput-pd-autoscaling-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
