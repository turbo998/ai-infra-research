import json
import unittest
from pathlib import Path
from experiments.enterprise_milestone_705_erp_crm_itsm_hcm_agent_integration_saga_obo_sizer.run import (
    build_milestone_705_erp_crm_agent_integration_results,
)


class TestEnterpriseMilestone705ErpCrmItsmHcmAgentIntegrationSagaOboSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_milestone_705_erp_crm_agent_integration_results()
        self.assertEqual(data["deliverable_number"], 705)

        wb = data["workload_baseline"]
        self.assertEqual(wb["cross_system_workflow_share_pct"], 64.0)
        self.assertEqual(wb["unauthorized_erp_write_rate_pct"], 0.0)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_four_siloed_vendor_ai_addons"]
        sb = schemes["scheme_b_naive_direct_llm_rest_shared_key"]
        sc = schemes["scheme_c_unified_mcp_obo_saga_24xh200_recommended"]

        self.assertEqual(sa["three_year_tco_usd"], 14550000)
        self.assertEqual(sb["partial_saga_dirty_write_pct"], 6.8)
        self.assertEqual(sc["shared_gpu_pool"], 24)
        self.assertEqual(sc["cross_system_auto_completion_pct"], 96.4)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 10398192)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_milestone_705_erp_crm_itsm_hcm_agent_integration_saga_obo_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 705)

        expected_files = [
            "assets/svg/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-faq-summary.svg",
            "docs/components/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-faq.md",
            "docs/components/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-faq.en.md",
            "docs/reports/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer.html",
            "docs/reports/enterprise-milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-cards.html",
            "docs/h5/milestone-705-erp-crm-itsm-hcm-agent-integration-saga-obo-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
