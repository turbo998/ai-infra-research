import unittest
from experiments.enterprise_parallelism_tp_pp_dp_ep_speculative_fp8_dense_moe_891.run import evaluate_parallelism_acceleration_891


class TestEnterpriseParallelism891(unittest.TestCase):
    def test_parallelism_metrics(self) -> None:
        res = evaluate_parallelism_acceleration_891()
        self.assertEqual(res["guide_id"], 891)
        self.assertEqual(res["h5_id"], 506)
        target = res["target_attention_dp_expert_ep"]
        self.assertAlmostEqual(target["expected_tokens_per_step_mtp"], 3.04, places=2)
        self.assertEqual(target["fleet_h200_gpus"], 36)


if __name__ == "__main__":
    unittest.main()
