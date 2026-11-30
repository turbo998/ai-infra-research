import unittest
from experiments.enterprise_offline_batch_llm_token_factory_spot_backfill_sizer.run import (
    build_offline_batch_token_factory_report,
)


class TestEnterpriseOfflineBatchLlmTokenFactorySpotBackfillSizer(unittest.TestCase):
    def test_report_metrics_and_invariants(self) -> None:
        report = build_offline_batch_token_factory_report()
        self.assertEqual(report["entry_id"], 674)
        schemes = report["schemes"]
        summary = report["summary"]

        api = schemes["cloud_managed_batch_api_50pct_off"]
        fifo = schemes["naive_fifo_ondemand_tp4_bf16"]
        spot_naive = schemes["uncoordinated_spot_tp8_no_ckpt"]
        rec = schemes["prefix_sorted_tp2_fp8_spot_backfill_recommended"]

        # Throughput and GPU reduction invariants
        self.assertEqual(fifo["per_gpu_effective_tok_s"], 6_450)
        self.assertEqual(rec["per_gpu_effective_tok_s"], 22_200)
        self.assertAlmostEqual(summary["per_gpu_throughput_speedup_vs_naive_fifo_x"], 3.44, places=2)
        self.assertEqual(fifo["total_h200_gpus_required"], 360)
        self.assertEqual(rec["total_h200_gpus_required"], 108)
        self.assertEqual(rec["backfill_h200_gpus_used"], 32)
        self.assertEqual(rec["incremental_spot_or_ondemand_gpus"], 76)
        self.assertAlmostEqual(summary["gpu_fleet_reduction_vs_naive_fifo_pct"], 70.0, places=1)

        # Prefix hit rate, length bubble, and Spot waste invariants
        self.assertGreater(rec["prefix_cache_hit_rate_pct"], 98.0)
        self.assertLess(rec["length_bucket_bubble_pct"], 5.0)
        self.assertLess(rec["spot_preemption_waste_pct"], 1.0)
        self.assertGreater(spot_naive["spot_preemption_waste_pct"], 25.0)

        # SLA and cost invariants
        self.assertLessEqual(rec["p99_completion_time_hours"], 12.0)
        self.assertAlmostEqual(rec["cost_per_1m_blended_tokens_usd"], 0.0119, places=4)
        self.assertAlmostEqual(api["cost_per_1m_blended_tokens_usd"], 0.8200, places=4)
        self.assertGreater(summary["cost_reduction_vs_cloud_batch_api_pct"], 98.0)
        self.assertGreater(summary["cost_reduction_vs_naive_fifo_pct"], 92.0)


if __name__ == "__main__":
    unittest.main()
