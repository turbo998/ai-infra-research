import json
import unittest
from pathlib import Path
from experiments.enterprise_conversational_bi_text2sql_fabric_genie_cortex_vllm_sizer.run import (
    build_conversational_bi_text2sql_results,
)


class TestEnterpriseConversationalBiText2sqlFabricGenieCortexVllmSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_conversational_bi_text2sql_results()
        self.assertEqual(data["deliverable_number"], 702)

        wb = data["workload_baseline"]
        self.assertEqual(wb["raw_ddl_prompt_tokens"], 24000)
        self.assertEqual(wb["semantic_pruned_prompt_tokens"], 3840)
        self.assertEqual(wb["verified_semantic_execution_accuracy_pct"], 93.8)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_naive_raw_ddl_prompt_dump"]
        sb = schemes["scheme_b_pure_per_seat_commercial_bi_addon"]
        sc = schemes["scheme_c_verified_mdl_semantic_golden_sql_16xh200_recommended"]

        self.assertEqual(sa["deployed_gpus"], 48)
        self.assertEqual(sb["three_year_tco_usd"], 16200000)
        self.assertEqual(sc["deployed_gpus"], 16)
        self.assertEqual(sc["rls_permission_bypass_risk_pct"], 0.0)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 2087808)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_conversational_bi_text2sql_fabric_genie_cortex_vllm_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 702)

        expected_files = [
            "assets/svg/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-faq-summary.svg",
            "docs/components/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-faq.md",
            "docs/components/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-faq.en.md",
            "docs/reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer.html",
            "docs/reports/enterprise-conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-cards.html",
            "docs/h5/conversational-bi-text2sql-fabric-genie-cortex-vllm-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
