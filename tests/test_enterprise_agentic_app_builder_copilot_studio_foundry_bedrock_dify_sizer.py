import json
import unittest
from pathlib import Path
from experiments.enterprise_agentic_app_builder_copilot_studio_foundry_bedrock_dify_sizer.run import (
    build_agentic_app_builder_platform_results,
)


class TestEnterpriseAgenticAppBuilderCopilotStudioFoundryBedrockDifySizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_agentic_app_builder_platform_results()
        self.assertEqual(data["deliverable_number"], 704)

        wb = data["workload_baseline"]
        self.assertEqual(wb["deployed_internal_ai_apps"], 300)
        self.assertEqual(wb["aggregate_peak_qps"], 280.0)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_pure_per_message_lowcode_billing"]
        sb = schemes["scheme_b_ungoverned_per_team_shadow_it_silos"]
        sc = schemes["scheme_c_dual_track_studio_plus_shared_28xh200_recommended"]

        self.assertEqual(sa["three_year_tco_usd"], 4590000)
        self.assertEqual(sb["shared_gpu_pool"], 72)
        self.assertEqual(sc["shared_gpu_pool"], 28)
        self.assertEqual(sc["governance_audit_coverage_pct"], 100.0)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 2763168)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_agentic_app_builder_copilot_studio_foundry_bedrock_dify_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 704)

        expected_files = [
            "assets/svg/enterprise-agentic-app-builder-copilot-studio-foundry-bedrock-dify-sizer-faq-summary.svg",
            "docs/components/enterprise-agentic-app-builder-copilot-studio-foundry-bedrock-dify-sizer-faq.md",
            "docs/components/enterprise-agentic-app-builder-copilot-studio-foundry-bedrock-dify-sizer-faq.en.md",
            "docs/reports/enterprise-agentic-app-builder-copilot-studio-foundry-bedrock-dify-sizer.html",
            "docs/reports/enterprise-agentic-app-builder-copilot-studio-foundry-bedrock-dify-sizer-cards.html",
            "docs/h5/agentic-app-builder-copilot-studio-foundry-bedrock-dify-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
