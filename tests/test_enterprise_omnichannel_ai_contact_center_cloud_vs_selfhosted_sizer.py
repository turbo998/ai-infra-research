import json
import unittest
from pathlib import Path
from experiments.enterprise_omnichannel_ai_contact_center_cloud_vs_selfhosted_sizer.run import (
    build_omnichannel_contact_center_results,
)


class TestEnterpriseOmnichannelAiContactCenterCloudVsSelfhostedSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_omnichannel_contact_center_results()
        self.assertEqual(data["deliverable_number"], 701)

        wb = data["workload_baseline"]
        self.assertEqual(wb["concurrent_peak_sessions"], 2500)
        self.assertEqual(wb["tier1_ai_containment_rate_pct"], 72.0)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_pure_commercial_ccaas_per_minute_saas"]
        sb = schemes["scheme_b_pure_cloud_managed_paygo_no_cache"]
        sc = schemes["scheme_c_hybrid_aks_l40s_h200_plus_cloud_burst_recommended"]

        self.assertEqual(sa["three_year_tco_usd"], 6372000)
        self.assertEqual(sb["three_year_tco_usd"], 4104000)
        self.assertEqual(sc["l40s_gpus"], 4)
        self.assertEqual(sc["h200_gpus"], 16)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 4358808)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_omnichannel_ai_contact_center_cloud_vs_selfhosted_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 701)

        expected_files = [
            "assets/svg/enterprise-omnichannel-ai-contact-center-cloud-vs-selfhosted-sizer-faq-summary.svg",
            "docs/components/enterprise-omnichannel-ai-contact-center-cloud-vs-selfhosted-sizer-faq.md",
            "docs/components/enterprise-omnichannel-ai-contact-center-cloud-vs-selfhosted-sizer-faq.en.md",
            "docs/reports/enterprise-omnichannel-ai-contact-center-cloud-vs-selfhosted-sizer.html",
            "docs/reports/enterprise-omnichannel-ai-contact-center-cloud-vs-selfhosted-sizer-cards.html",
            "docs/h5/omnichannel-ai-contact-center-cloud-vs-selfhosted-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
