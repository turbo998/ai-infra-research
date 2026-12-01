import unittest
from experiments.enterprise_aiops_log_trace_rca_sre_agent_datadog_otel_sizer.run import run_model


class TestEnterpriseAiopsLogTraceRcaSizer(unittest.TestCase):
    def test_aiops_funnel_and_mttr(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 710)
        self.assertEqual(res["token_funnel"]["drain3_compression_ratio"], 120.0)
        self.assertEqual(res["token_funnel"]["mttr_reduction_pct"], 91.2)
        self.assertEqual(res["token_funnel"]["three_year_savings_pct"], 73.6)
        self.assertEqual(res["platforms"][-1]["rca_top1_accuracy_pct"], 94.6)


if __name__ == "__main__":
    unittest.main()
