import unittest
from experiments.enterprise_long_context_2d_usp_ulysses_zigzag_tiered_kv_897.run import evaluate_long_context_usp_897


class TestEnterpriseLongContextUsp897(unittest.TestCase):
    def test_2d_usp_and_l2_restore(self) -> None:
        res = evaluate_long_context_usp_897()
        self.assertEqual(res["guide_id"], 897)
        self.assertEqual(res["h5_id"], 512)
        target = res["target_2d_usp_zigzag_l2_ddr5"]
        self.assertEqual(target["causal_mask_bubble_pct"], 0.0)
        self.assertAlmostEqual(target["p99_ttft_seconds"], 1.65, places=2)
        self.assertEqual(target["fleet_h200_gpus"], 24)


if __name__ == "__main__":
    unittest.main()
