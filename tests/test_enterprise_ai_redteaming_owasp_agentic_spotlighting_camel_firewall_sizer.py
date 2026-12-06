import unittest
from experiments.enterprise_ai_redteaming_owasp_agentic_spotlighting_camel_firewall_sizer.run import (
    evaluate_ai_redteaming_camel_sizer,
)


class TestEnterpriseAiRedTeamingCamelSizer(unittest.TestCase):
    def test_redteaming_camel_metrics(self) -> None:
        res = evaluate_ai_redteaming_camel_sizer()
        self.assertEqual(res["guide_id"], 823)
        base = res["baseline_inline_70b_judge"]
        tgt = res["target_spotlighting_camel_cedar"]
        self.assertEqual(base["security_h200_gpus"], 48)
        self.assertEqual(tgt["security_h200_gpus"], 12)
        self.assertLess(tgt["residual_xpia_asr_pct"], 0.1)
        self.assertEqual(tgt["exfiltration_success_pct"], 0.0)
        self.assertAlmostEqual(tgt["three_year_savings_usd_m"], 6.19, places=2)


if __name__ == "__main__":
    unittest.main()
