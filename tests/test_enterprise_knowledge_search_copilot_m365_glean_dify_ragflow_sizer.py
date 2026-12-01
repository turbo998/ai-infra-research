import json
import unittest
from pathlib import Path
from experiments.enterprise_knowledge_search_copilot_m365_glean_dify_ragflow_sizer.run import (
    build_enterprise_knowledge_search_copilot_results,
)


class TestEnterpriseKnowledgeSearchCopilotM365GleanDifyRagflowSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_enterprise_knowledge_search_copilot_results()
        self.assertEqual(data["deliverable_number"], 703)

        wb = data["workload_baseline"]
        self.assertEqual(wb["total_employees"], 10000)
        self.assertEqual(wb["tier1_power_user_seats"], 1500)
        self.assertEqual(wb["acl_permission_leak_rate_pct"], 0.0)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_blanket_100pct_per_seat_saas"]
        sb = schemes["scheme_b_naive_diy_rag_nightly_acl_sync"]
        sc = schemes["scheme_c_role_tiered_15_85_hybrid_recommended"]

        self.assertEqual(sa["three_year_tco_usd"], 10800000)
        self.assertEqual(sb["acl_permission_leak_pct"], 3.2)
        self.assertEqual(sc["m365_or_glean_seats"], 1500)
        self.assertEqual(sc["three_year_tco_usd"], 2923632)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 7876368)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_knowledge_search_copilot_m365_glean_dify_ragflow_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 703)

        expected_files = [
            "assets/svg/enterprise-knowledge-search-copilot-m365-glean-dify-ragflow-sizer-faq-summary.svg",
            "docs/components/enterprise-knowledge-search-copilot-m365-glean-dify-ragflow-sizer-faq.md",
            "docs/components/enterprise-knowledge-search-copilot-m365-glean-dify-ragflow-sizer-faq.en.md",
            "docs/reports/enterprise-knowledge-search-copilot-m365-glean-dify-ragflow-sizer.html",
            "docs/reports/enterprise-knowledge-search-copilot-m365-glean-dify-ragflow-sizer-cards.html",
            "docs/h5/knowledge-search-copilot-m365-glean-dify-ragflow-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
