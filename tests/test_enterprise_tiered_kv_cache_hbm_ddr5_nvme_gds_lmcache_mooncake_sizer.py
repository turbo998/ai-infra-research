import unittest
from experiments.enterprise_tiered_kv_cache_hbm_ddr5_nvme_gds_lmcache_mooncake_sizer.run import run_model


class TestEnterpriseTieredKvCachePoolSizer(unittest.TestCase):
    def test_three_tier_kv_hit_and_fleet_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["cache_hierarchy_metrics"]["total_3tier_hit_pct"], 94.6, places=1)
        self.assertAlmostEqual(res["cache_hierarchy_metrics"]["ttft_speedup_x"], 6.37, places=2)
        self.assertEqual(res["fleet_and_tco"]["hbm_only_h200_gpus"], 80)
        self.assertEqual(res["fleet_and_tco"]["three_tier_h200_gpus"], 24)
        self.assertEqual(res["fleet_and_tco"]["net_3yr_savings_usd"], 4_218_000.0)


if __name__ == "__main__":
    unittest.main()
