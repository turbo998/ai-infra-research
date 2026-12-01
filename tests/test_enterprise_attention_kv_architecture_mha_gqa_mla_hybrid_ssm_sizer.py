import json
import unittest
from pathlib import Path
from experiments.enterprise_attention_kv_architecture_mha_gqa_mla_hybrid_ssm_sizer.run import (
    build_attention_kv_architecture_results,
)


class TestEnterpriseAttentionKvArchitectureMhaGqaMlaHybridSsmSizer(unittest.TestCase):
    def test_results_and_deliverables(self) -> None:
        data = build_attention_kv_architecture_results()
        self.assertEqual(data["deliverable_number"], 693)

        profiles = {p["architecture_id"]: p for p in data["architecture_kv_profiles"]}
        self.assertEqual(profiles["MHA_BF16_80L"]["kib_per_token"], 2560.0)
        self.assertEqual(profiles["GQA8_FP8_80L"]["kib_per_token"], 160.0)
        self.assertEqual(profiles["MLA_FP8_61L"]["kib_per_token"], 34.3125)
        self.assertEqual(profiles["HYBRID_3TO1_FP8_80L"]["kib_per_token"], 40.0)

        schemes = data["three_scheme_comparison"]
        sa = schemes["scheme_a_gqa8_bf16_colocated"]
        sb = schemes["scheme_b_gqa8_fp8_pd_disaggregated"]
        sc = schemes["scheme_c_mla_or_hybrid_pd_recommended"]

        self.assertEqual(sa["deployed_gpus"], 96)
        self.assertEqual(sb["deployed_gpus"], 56)
        self.assertEqual(sc["deployed_gpus"], 28)
        self.assertEqual(sc["three_year_savings_vs_scheme_a_usd"], 4436592)

        root = Path(__file__).resolve().parents[1]
        json_path = root / "experiments" / "enterprise_attention_kv_architecture_mha_gqa_mla_hybrid_ssm_sizer" / "results.json"
        self.assertTrue(json_path.exists())
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["deliverable_number"], 693)

        expected_files = [
            "assets/svg/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-faq-summary.svg",
            "docs/components/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-faq.md",
            "docs/components/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-faq.en.md",
            "docs/reports/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer.html",
            "docs/reports/enterprise-attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-cards.html",
            "docs/h5/attention-kv-architecture-mha-gqa-mla-hybrid-ssm-sizer-lab.html",
        ]
        for rel in expected_files:
            self.assertTrue((root / rel).exists(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
