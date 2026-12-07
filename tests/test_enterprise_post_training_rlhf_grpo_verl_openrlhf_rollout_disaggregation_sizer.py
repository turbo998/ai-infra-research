import unittest
from experiments.enterprise_post_training_rlhf_grpo_verl_openrlhf_rollout_disaggregation_sizer.run import (
    evaluate_enterprise_post_training_grpo_sizer,
)


class TestEnterprisePostTrainingGrpoSizer(unittest.TestCase):
    def test_enterprise_post_training_grpo_metrics(self) -> None:
        res = evaluate_enterprise_post_training_grpo_sizer()
        self.assertEqual(res["guide_id"], 874)
        base = res["baseline_naive_fsdp_colocated_rollout"]
        tgt = res["target_verl_disaggregated_vllm_fp8_rollout"]
        self.assertEqual(base["h200_gpus"], 64)
        self.assertEqual(tgt["h200_gpus"], 32)
        self.assertEqual(tgt["cluster_effective_mfu_pct"], 58.6)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 2.31, places=2)


if __name__ == "__main__":
    unittest.main()
