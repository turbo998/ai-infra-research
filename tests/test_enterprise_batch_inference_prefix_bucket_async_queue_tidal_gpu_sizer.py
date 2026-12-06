import unittest
from experiments.enterprise_batch_inference_prefix_bucket_async_queue_tidal_gpu_sizer.run import (
    evaluate_batch_inference_sizer,
)


class TestEnterpriseBatchInferenceSizer(unittest.TestCase):
    def test_batch_inference_metrics(self) -> None:
        res = evaluate_batch_inference_sizer()
        self.assertEqual(res["guide_id"], 822)
        base = res["baseline_online_fifo_mix"]
        tgt = res["target_prefix_bucket_tidal"]
        self.assertEqual(base["dedicated_h200_gpus"], 96)
        self.assertEqual(tgt["dedicated_h200_gpus"], 16)
        self.assertGreater(tgt["kv_prefix_cache_hit_pct"], 94.0)
        self.assertAlmostEqual(tgt["throughput_speedup_x"], 3.85, places=2)
        self.assertAlmostEqual(tgt["three_year_savings_usd_m"], 5.76, places=2)


if __name__ == "__main__":
    unittest.main()
