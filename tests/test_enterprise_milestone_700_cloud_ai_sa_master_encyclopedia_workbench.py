import json
import unittest
from pathlib import Path
from experiments.enterprise_milestone_700_cloud_ai_sa_master_encyclopedia_workbench.run import (
    build_milestone_700_master_encyclopedia_results,
)


class TestEnterpriseMilestone700CloudAiSaMasterEncyclopediaWorkbench(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_milestone_700_master_encyclopedia_results()
        self.assertEqual(data["deliverable_number"], 700)

        scale = data["repository_scale_metrics"]
        self.assertEqual(scale["milestone_number"], 700)
        self.assertEqual(scale["total_bilingual_guides_with_flagships"], 702)
        self.assertEqual(len(data["four_core_pillars_summary"]), 4)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_unoptimized_enterprise_silos"]
        sb = schemes["scheme_b_partial_point_optimizations"]
        sc = schemes["scheme_c_milestone_700_full_four_pillar_architecture"]

        self.assertEqual(sa["total_h200_equivalent_gpus"], 320)
        self.assertEqual(sb["total_h200_equivalent_gpus"], 148)
        self.assertEqual(sc["total_h200_equivalent_gpus"], 68)
        self.assertEqual(sc["cost_per_1m_goodput_tokens_usd"], 0.042)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 16441488)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_milestone_700_cloud_ai_sa_master_encyclopedia_workbench" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 700)

        expected_files = [
            "assets/svg/enterprise-milestone-700-cloud-ai-sa-master-encyclopedia-workbench-faq-summary.svg",
            "docs/components/enterprise-milestone-700-cloud-ai-sa-master-encyclopedia-workbench-faq.md",
            "docs/components/enterprise-milestone-700-cloud-ai-sa-master-encyclopedia-workbench-faq.en.md",
            "docs/reports/enterprise-milestone-700-cloud-ai-sa-master-encyclopedia-workbench.html",
            "docs/reports/enterprise-milestone-700-cloud-ai-sa-master-encyclopedia-workbench-cards.html",
            "docs/h5/milestone-700-cloud-ai-sa-master-encyclopedia-workbench-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
