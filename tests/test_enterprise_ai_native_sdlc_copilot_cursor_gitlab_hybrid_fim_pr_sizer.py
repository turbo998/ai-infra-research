import json
import unittest
from pathlib import Path
from experiments.enterprise_ai_native_sdlc_copilot_cursor_gitlab_hybrid_fim_pr_sizer.run import (
    build_ai_native_sdlc_platform_results,
)


class TestEnterpriseAiNativeSdlcCopilotCursorGitlabHybridFimPrSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_ai_native_sdlc_platform_results()
        self.assertEqual(data["deliverable_number"], 706)

        wb = data["workload_baseline"]
        self.assertEqual(wb["software_engineers"], 3000)
        self.assertEqual(wb["debounced_75ms_fim_qps"], 122.0)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_uncapped_frontier_seat_plus_token_overages"]
        sb = schemes["scheme_b_100pct_small_local_models_only"]
        sc = schemes["scheme_c_hybrid_85_local_15_frontier_recommended"]

        self.assertEqual(sa["three_year_tco_usd"], 10152000)
        self.assertEqual(sb["pr_defect_catch_rate_pct"], 72.0)
        self.assertEqual(sc["l40s_gpus"], 8)
        self.assertEqual(sc["h200_gpus"], 16)
        self.assertEqual(sc["pr_defect_catch_rate_pct"], 91.2)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 6969600)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_ai_native_sdlc_copilot_cursor_gitlab_hybrid_fim_pr_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 706)

        expected_files = [
            "assets/svg/enterprise-ai-native-sdlc-copilot-cursor-gitlab-hybrid-fim-pr-sizer-faq-summary.svg",
            "docs/components/enterprise-ai-native-sdlc-copilot-cursor-gitlab-hybrid-fim-pr-sizer-faq.md",
            "docs/components/enterprise-ai-native-sdlc-copilot-cursor-gitlab-hybrid-fim-pr-sizer-faq.en.md",
            "docs/reports/enterprise-ai-native-sdlc-copilot-cursor-gitlab-hybrid-fim-pr-sizer.html",
            "docs/reports/enterprise-ai-native-sdlc-copilot-cursor-gitlab-hybrid-fim-pr-sizer-cards.html",
            "docs/h5/ai-native-sdlc-copilot-cursor-gitlab-hybrid-fim-pr-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
