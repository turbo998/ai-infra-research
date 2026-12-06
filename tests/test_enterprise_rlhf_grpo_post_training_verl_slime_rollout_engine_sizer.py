import unittest
from experiments.enterprise_rlhf_grpo_post_training_verl_slime_rollout_engine_sizer.run import (
    evaluate_rlhf_grpo_verl_slime_sizer,
)


class TestRlhfGrpoVerlSlimeSizer(unittest.TestCase):
    def test_grpo_rollout_metrics(self) -> None:
        res = evaluate_rlhf_grpo_verl_slime_sizer()
        self.assertEqual(res["Guide_ID"], "#798")
        opt_d = res["Architecture_Comparison"]["OptionD_Async_veRL_Slime_Partial_Rollout"]
        self.assertEqual(opt_d["Weight_Sync_s"], 1.8)
        self.assertEqual(opt_d["Tail_Straggler_Bubble_Pct"], 8.4)
        self.assertEqual(opt_d["Speedup_vs_OptionA_x"], 4.12)
        self.assertEqual(opt_d["TCO_Reduction_Pct"], 75.7)


if __name__ == "__main__":
    unittest.main()
