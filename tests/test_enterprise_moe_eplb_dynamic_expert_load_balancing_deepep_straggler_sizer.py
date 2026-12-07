import unittest
from experiments.enterprise_moe_eplb_dynamic_expert_load_balancing_deepep_straggler_sizer.run import (
    evaluate_moe_eplb_expert_load_balancing_sizer,
)


class TestEnterpriseMoeEplbSizer(unittest.TestCase):
    def test_moe_eplb_metrics(self) -> None:
        res = evaluate_moe_eplb_expert_load_balancing_sizer()
        self.assertEqual(res["guide_id"], 846)
        base = res["baseline_static_expert_placement"]
        tgt = res["target_hierarchical_eplb_deepep"]
        self.assertEqual(base["total_h200_gpus"], 96)
        self.assertEqual(tgt["total_h200_gpus"], 40)
        self.assertLess(tgt["hot_expert_max_to_mean_skew_x"], 1.15)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 4.03, places=2)


if __name__ == "__main__":
    unittest.main()
