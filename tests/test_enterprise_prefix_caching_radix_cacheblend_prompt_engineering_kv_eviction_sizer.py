import unittest
from experiments.enterprise_prefix_caching_radix_cacheblend_prompt_engineering_kv_eviction_sizer.run import (
    evaluate_prefix_caching_cacheblend_sizer,
)


class TestEnterprisePrefixCachingCacheblendSizer(unittest.TestCase):
    def test_prefix_caching_metrics(self) -> None:
        res = evaluate_prefix_caching_cacheblend_sizer()
        self.assertEqual(res["guide_id"], 843)
        base = res["baseline_dynamic_header_round_robin"]
        tgt = res["target_static_prefix_cacheblend_sticky"]
        self.assertEqual(base["total_h200_gpus"], 96)
        self.assertEqual(tgt["total_h200_gpus"], 24)
        self.assertEqual(tgt["effective_kv_cache_hit_pct"], 89.4)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 5.18, places=2)


if __name__ == "__main__":
    unittest.main()
