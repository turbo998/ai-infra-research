import unittest
from experiments.enterprise_moe_eplb_expert_load_balancing_straggler_943.run import evaluate_moe_eplb_straggler_943


class TestEnterpriseMoeEplbStraggler943(unittest.TestCase):
    def test_moe_eplb_skew_and_savings(self) -> None:
        res = evaluate_moe_eplb_straggler_943()
        self.assertEqual(res["guide_id"], 943)
        self.assertEqual(res["h5_id"], 558)
        target = res["target_deepseek_eplb"]
        self.assertAlmostEqual(target["max_to_avg_load_skew_x"], 1.08, places=2)
        self.assertEqual(target["optimized_h200_gpus"], 40)
        self.assertAlmostEqual(target["savings_usd_m"], 4.03, places=2)


if __name__ == "__main__":
    unittest.main()
