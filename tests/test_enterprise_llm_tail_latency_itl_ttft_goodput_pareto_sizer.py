import unittest
from experiments.enterprise_llm_tail_latency_itl_ttft_goodput_pareto_sizer.run import run_model


class TestEnterpriseLLMTailLatencyGoodputPareto747(unittest.TestCase):
    def test_tail_latency_goodput_pareto_747(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 747)
        best = res["configs"][-1]
        self.assertEqual(best["sla_goodput_pct"], 99.6)
        self.assertEqual(best["p99_itl_ms"], 14.8)
        self.assertEqual(res["summary"]["effective_cost_reduction_vs_overload_x"], 2.68)
        self.assertEqual(res["summary"]["three_year_savings_vs_colocated_88gpu_usd"], 3_392_688)


if __name__ == "__main__":
    unittest.main()
