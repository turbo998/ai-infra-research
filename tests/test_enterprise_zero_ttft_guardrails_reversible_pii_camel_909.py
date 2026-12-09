import unittest
from experiments.enterprise_zero_ttft_guardrails_reversible_pii_camel_909.run import evaluate_zero_ttft_guardrails_909


class TestEnterpriseZeroTtftGuardrails909(unittest.TestCase):
    def test_speculative_guardrails_and_camel(self) -> None:
        res = evaluate_zero_ttft_guardrails_909()
        self.assertEqual(res["guide_id"], 909)
        self.assertEqual(res["h5_id"], 524)
        target = res["target_speculative_sidecar_camel"]
        self.assertEqual(target["exposed_delta_ttft_ms"], 2.4)
        self.assertEqual(target["residual_xpia_asr_pct"], 0.08)
        self.assertAlmostEqual(target["savings_vs_cloud_api_usd_m"], 3.82, places=2)


if __name__ == "__main__":
    unittest.main()
