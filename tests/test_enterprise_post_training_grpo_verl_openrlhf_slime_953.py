import unittest
from experiments.enterprise_post_training_grpo_verl_openrlhf_slime_953.run import evaluate_post_training_grpo_953


class TestEnterprisePostTrainingGrpo953(unittest.TestCase):
    def test_grpo_partial_rollout_and_mfu(self) -> None:
        res = evaluate_post_training_grpo_953()
        self.assertEqual(res["guide_id"], 953)
        self.assertEqual(res["h5_id"], 568)
        target = res["target_async_partial_rollout"]
        self.assertAlmostEqual(target["straggler_bubble_pct"], 6.2, places=1)
        self.assertEqual(target["optimized_h200_gpus"], 32)
        self.assertAlmostEqual(target["savings_usd_m"], 2.31, places=2)


if __name__ == "__main__":
    unittest.main()
