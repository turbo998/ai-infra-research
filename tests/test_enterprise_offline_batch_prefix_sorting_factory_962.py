import unittest
from experiments.enterprise_offline_batch_prefix_sorting_factory_962.run import evaluate_offline_batch_prefix_sorting_962


class TestEnterpriseOfflineBatchPrefixSorting962(unittest.TestCase):
    def test_prefix_sorting_speedup_and_zero_dedicated_gpus(self) -> None:
        res = evaluate_offline_batch_prefix_sorting_962()
        self.assertEqual(res["guide_id"], 962)
        self.assertEqual(res["h5_id"], 577)
        target = res["target_sorted_nighttime_borrowed"]
        self.assertAlmostEqual(target["throughput_speedup_x"], 3.40, places=2)
        self.assertEqual(target["dedicated_batch_h200_gpus"], 0)
        self.assertAlmostEqual(target["savings_usd_m"], 3.34, places=2)


if __name__ == "__main__":
    unittest.main()
