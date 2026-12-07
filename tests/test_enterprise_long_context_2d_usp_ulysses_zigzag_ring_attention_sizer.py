import unittest
from experiments.enterprise_long_context_2d_usp_ulysses_zigzag_ring_attention_sizer.run import (
    evaluate_long_context_2d_usp_sizer,
)


class TestEnterpriseLongContext2dUspSizer(unittest.TestCase):
    def test_long_context_2d_usp_metrics(self) -> None:
        res = evaluate_long_context_2d_usp_sizer()
        self.assertEqual(res["guide_id"], 851)
        base = res["baseline_1d_tp_or_naive_ring"]
        tgt = res["target_2d_usp_ulysses_zigzag_ring"]
        self.assertEqual(base["total_h200_gpus"], 96)
        self.assertEqual(tgt["total_h200_gpus"], 24)
        self.assertEqual(tgt["causal_mask_idle_bubble_pct"], 0.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 5.18, places=2)


if __name__ == "__main__":
    unittest.main()
