import unittest
from experiments.enterprise_model_family_llama4_qwen3_deepseek_parallelism_932.run import evaluate_model_family_parallelism_932


class TestEnterpriseModelFamilyParallelism932(unittest.TestCase):
    def test_model_family_and_dp_ep_metrics(self) -> None:
        res = evaluate_model_family_parallelism_932()
        self.assertEqual(res["guide_id"], 932)
        self.assertEqual(res["h5_id"], 547)
        self.assertAlmostEqual(res["model_families"]["qwen3_235b_a22b_moe"]["tpot_ms"], 4.6, places=1)
        target = res["target_optimal_parallelism"]
        self.assertEqual(target["optimal_h200_gpus"], 32)
        self.assertEqual(target["per_gpu_throughput_tok_s"], 1880)
        self.assertAlmostEqual(target["savings_usd_m"], 4.61, places=2)


if __name__ == "__main__":
    unittest.main()
