import unittest
from experiments.enterprise_genai_saas_monetization_credit_pricing_margin_throttling_sizer.run import (
    evaluate_genai_saas_monetization_sizer,
)


class TestEnterpriseGenAiSaasMonetizationSizer(unittest.TestCase):
    def test_saas_monetization_metrics(self) -> None:
        res = evaluate_genai_saas_monetization_sizer()
        self.assertEqual(res["guide_id"], 834)
        base = res["baseline_unlimited_flat_rate"]
        tgt = res["target_hybrid_credit_htb"]
        self.assertEqual(base["total_h200_gpus"], 120)
        self.assertEqual(tgt["total_h200_gpus"], 36)
        self.assertEqual(tgt["gross_margin_pct"], 78.5)
        self.assertAlmostEqual(tgt["three_year_cogs_savings_usd_m"], 6.05, places=2)


if __name__ == "__main__":
    unittest.main()
