import json
import unittest
from pathlib import Path
from experiments.enterprise_milestone_708_eight_scenario_ai_portfolio_cto_roi_workbench.run import (
    build_milestone_708_eight_scenario_portfolio_results,
)


class TestEnterpriseMilestone708EightScenarioAiPortfolioCtoRoiWorkbench(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_milestone_708_eight_scenario_portfolio_results()
        self.assertEqual(data["deliverable_number"], 708)
        self.assertEqual(len(data["eight_scenario_portfolio"]), 8)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_blanket_per_seat_and_per_unit_commercial_saas"]
        sb = schemes["scheme_b_uncoordinated_per_bu_shadow_gpu_silos"]
        sc = schemes["scheme_c_milestone_708_hybrid_cto_blueprint_recommended"]

        self.assertEqual(sa["three_year_total_tco_usd"], 75407424)
        self.assertEqual(sb["three_year_total_tco_usd"], 34820000)
        self.assertEqual(sc["three_year_total_tco_usd"], 18443156)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 56964268)
        self.assertEqual(sc["portfolio_tco_reduction_pct"], 75.5)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_milestone_708_eight_scenario_ai_portfolio_cto_roi_workbench" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 708)

        expected_files = [
            "assets/svg/enterprise-milestone-708-eight-scenario-ai-portfolio-cto-roi-workbench-faq-summary.svg",
            "docs/components/enterprise-milestone-708-eight-scenario-ai-portfolio-cto-roi-workbench-faq.md",
            "docs/components/enterprise-milestone-708-eight-scenario-ai-portfolio-cto-roi-workbench-faq.en.md",
            "docs/reports/enterprise-milestone-708-eight-scenario-ai-portfolio-cto-roi-workbench.html",
            "docs/reports/enterprise-milestone-708-eight-scenario-ai-portfolio-cto-roi-workbench-cards.html",
            "docs/h5/milestone-708-eight-scenario-ai-portfolio-cto-roi-workbench-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
