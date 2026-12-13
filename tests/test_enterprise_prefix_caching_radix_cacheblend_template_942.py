import unittest
from experiments.enterprise_prefix_caching_radix_cacheblend_template_942.run import evaluate_prefix_caching_cacheblend_942


class TestEnterprisePrefixCachingCacheblend942(unittest.TestCase):
    def test_prefix_cache_and_cacheblend_metrics(self) -> None:
        res = evaluate_prefix_caching_cacheblend_942()
        self.assertEqual(res["guide_id"], 942)
        self.assertEqual(res["h5_id"], 557)
        target = res["target_static_first_cacheblend"]
        self.assertAlmostEqual(target["effective_kv_reuse_pct"], 89.4, places=1)
        self.assertEqual(target["optimized_h200_gpus"], 24)
        self.assertAlmostEqual(target["savings_usd_m"], 5.18, places=2)


if __name__ == "__main__":
    unittest.main()
