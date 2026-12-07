import unittest
from experiments.enterprise_ai_guardrails_content_safety_vs_speculative_streaming_sidecar_sizer.run import (
    evaluate_enterprise_ai_guardrails_sidecar_sizer,
)


class TestEnterpriseAiGuardrailsSidecarSizer(unittest.TestCase):
    def test_enterprise_ai_guardrails_metrics(self) -> None:
        res = evaluate_enterprise_ai_guardrails_sidecar_sizer()
        self.assertEqual(res["guide_id"], 863)
        base = res["baseline_serial_70b_judge"]
        tgt = res["target_parallel_speculative_l40s_sidecar"]
        self.assertEqual(base["moderation_h200_gpus"], 48)
        self.assertEqual(tgt["moderation_l40s_gpus"], 8)
        self.assertEqual(tgt["exposed_ttft_penalty_ms"], 4.5)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.26, places=2)


if __name__ == "__main__":
    unittest.main()
