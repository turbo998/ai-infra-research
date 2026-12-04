import unittest
from experiments.enterprise_hybrid_reasoning_think_router_pd_rebalance_sizer.run import run_model


class TestEnterpriseHybridReasoningRouterSizer752(unittest.TestCase):
    def test_hybrid_reasoning_router_752(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 752)
        best = res["strategies"][-1]
        self.assertEqual(best["h200_gpus"], 32)
        self.assertEqual(best["empty_answer_rate_pct"], 0.0)
        self.assertEqual(res["summary"]["gpu_reduction_vs_unbounded_pct"], 77.8)
        self.assertEqual(res["summary"]["three_year_savings_vs_unbounded_usd"], 7_307_328)


if __name__ == "__main__":
    unittest.main()
