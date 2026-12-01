import json
import unittest
from pathlib import Path
from experiments.enterprise_multimodal_marketing_content_studio_firefly_cloud_comfyui_sizer.run import (
    build_multimodal_marketing_studio_results,
)


class TestEnterpriseMultimodalMarketingContentStudioFireflyCloudComfyuiSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_multimodal_marketing_studio_results()
        self.assertEqual(data["deliverable_number"], 707)

        wb = data["workload_baseline"]
        self.assertEqual(wb["total_monthly_visual_assets"], 1200000)
        self.assertEqual(wb["c2pa_provenance_signing_coverage_pct"], 100.0)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_100pct_commercial_per_credit_api"]
        sb = schemes["scheme_b_ungated_opensource_diffusion_only"]
        sc = schemes["scheme_c_hybrid_10_90_with_vlm_c2pa_gate_recommended"]

        self.assertEqual(sa["three_year_tco_usd"], 6480000)
        self.assertEqual(sb["brand_defect_escape_rate_pct"], 9.4)
        self.assertEqual(sc["l40s_gpus"], 8)
        self.assertEqual(sc["h200_gpus"], 8)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 4755888)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_multimodal_marketing_content_studio_firefly_cloud_comfyui_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 707)

        expected_files = [
            "assets/svg/enterprise-multimodal-marketing-content-studio-firefly-cloud-comfyui-sizer-faq-summary.svg",
            "docs/components/enterprise-multimodal-marketing-content-studio-firefly-cloud-comfyui-sizer-faq.md",
            "docs/components/enterprise-multimodal-marketing-content-studio-firefly-cloud-comfyui-sizer-faq.en.md",
            "docs/reports/enterprise-multimodal-marketing-content-studio-firefly-cloud-comfyui-sizer.html",
            "docs/reports/enterprise-multimodal-marketing-content-studio-firefly-cloud-comfyui-sizer-cards.html",
            "docs/h5/multimodal-marketing-content-studio-firefly-cloud-comfyui-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
