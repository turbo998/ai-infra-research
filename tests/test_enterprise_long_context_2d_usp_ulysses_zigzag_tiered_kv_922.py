import unittest
from experiments.enterprise_long_context_2d_usp_ulysses_zigzag_tiered_kv_922.run import evaluate_long_context_2d_usp_922


class TestEnterpriseLongContext2dUsp922(unittest.TestCase):
    def test_2d_usp_metrics(self) -> None:
        res = evaluate_long_context_2d_usp_922()
        self.assertEqual(res["guide_id"], 922)
        self.assertEqual(res["h5_id"], 537)
        target = res["target_2d_usp_and_tiered_kv"]
        self.assertEqual(target["causal_mask_bubble_pct"], 0.0)
        self.assertEqual(target["p99_ttft_256k_sec"], 1.65)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 5.18, places=2)


if __name__ == "__main__":
    unittest.main()
