import unittest
from experiments.enterprise_llm_observability_otel_langfuse_judge_eval_sizer.run import run_model


class TestEnterpriseLlmObservabilityJudgeEvalSizer(unittest.TestCase):
    def test_observability_compression_and_judge_tco(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["workload"]["compressed_monthly_tb"], 1.67, places=2)
        self.assertEqual(res["fleet_and_tco"]["option_c_l40s_screener_gpus"], 2)
        self.assertEqual(res["fleet_and_tco"]["option_c_dedicated_h200_gpus"], 0)
        self.assertEqual(res["fleet_and_tco"]["net_3yr_savings_usd"], 5_946_000.0)
        self.assertAlmostEqual(res["fleet_and_tco"]["net_3yr_savings_pct"], 92.8, places=1)


if __name__ == "__main__":
    unittest.main()
