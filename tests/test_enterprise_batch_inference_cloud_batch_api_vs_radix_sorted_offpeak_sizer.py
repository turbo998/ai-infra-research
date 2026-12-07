import unittest
from experiments.enterprise_batch_inference_cloud_batch_api_vs_radix_sorted_offpeak_sizer.run import (
    evaluate_enterprise_batch_inference_sizer,
)


class TestEnterpriseBatchInferenceSizer(unittest.TestCase):
    def test_enterprise_batch_inference_metrics(self) -> None:
        res = evaluate_enterprise_batch_inference_sizer()
        self.assertEqual(res["guide_id"], 868)
        base = res["baseline_unsorted_dedicated_batch_cluster"]
        tgt = res["target_radix_sorted_plus_night_tidal_batch"]
        self.assertEqual(base["dedicated_batch_h200_gpus"], 64)
        self.assertEqual(tgt["dedicated_batch_h200_gpus"], 16)
        self.assertEqual(tgt["prefix_cache_hit_pct"], 94.5)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 3.46, places=2)


if __name__ == "__main__":
    unittest.main()
