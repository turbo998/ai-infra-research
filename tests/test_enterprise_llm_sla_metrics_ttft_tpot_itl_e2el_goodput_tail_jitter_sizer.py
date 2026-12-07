import unittest
from experiments.enterprise_llm_sla_metrics_ttft_tpot_itl_e2el_goodput_tail_jitter_sizer.run import (
    evaluate_llm_sla_metrics_tail_jitter_sizer,
)


class TestEnterpriseLlmSlaMetricsTailJitterSizer(unittest.TestCase):
    def test_llm_sla_metrics_tail_jitter(self) -> None:
        res = evaluate_llm_sla_metrics_tail_jitter_sizer()
        self.assertEqual(res["guide_id"], 841)
        base = res["baseline_untuned_serving_pool"]
        tgt = res["target_tail_hardened_goodput_pool"]
        self.assertEqual(base["total_h200_gpus"], 80)
        self.assertEqual(tgt["total_h200_gpus"], 32)
        self.assertGreater(base["p99_itl_token_interval_ms"], base["p99_tpot_request_mean_ms"])
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.46, places=2)


if __name__ == "__main__":
    unittest.main()
