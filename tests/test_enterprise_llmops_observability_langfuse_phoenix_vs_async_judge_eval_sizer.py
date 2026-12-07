import unittest
from experiments.enterprise_llmops_observability_langfuse_phoenix_vs_async_judge_eval_sizer.run import (
    evaluate_enterprise_llmops_observability_sizer,
)


class TestEnterpriseLlmopsObservabilitySizer(unittest.TestCase):
    def test_enterprise_llmops_observability_metrics(self) -> None:
        res = evaluate_enterprise_llmops_observability_sizer()
        self.assertEqual(res["guide_id"], 867)
        base = res["baseline_100pct_live_70b_judge"]
        tgt = res["target_otel_clickhouse_stratified_l40s_night_tidal"]
        self.assertEqual(base["dedicated_eval_h200_gpus"], 48)
        self.assertEqual(tgt["dedicated_eval_l40s_gpus"], 4)
        self.assertEqual(tgt["production_hot_path_latency_overhead_ms"], 0.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.22, places=2)


if __name__ == "__main__":
    unittest.main()
