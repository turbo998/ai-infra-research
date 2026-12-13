import unittest
from experiments.enterprise_ai_guardrails_confidential_gpu_tee_961.run import evaluate_ai_guardrails_gpu_tee_961


class TestEnterpriseAiGuardrailsGpuTee961(unittest.TestCase):
    def test_speculative_guardrail_latency_and_savings(self) -> None:
        res = evaluate_ai_guardrails_gpu_tee_961()
        self.assertEqual(res["guide_id"], 961)
        self.assertEqual(res["h5_id"], 576)
        target = res["target_speculative_dual_gate"]
        self.assertAlmostEqual(target["exposed_ttft_tax_ms"], 4.2, places=1)
        self.assertEqual(target["guardrail_l40s_gpus"], 2)
        self.assertAlmostEqual(target["savings_usd_m"], 1.69, places=2)


if __name__ == "__main__":
    unittest.main()
