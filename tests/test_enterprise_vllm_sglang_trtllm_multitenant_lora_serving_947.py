import unittest
from experiments.enterprise_vllm_sglang_trtllm_multitenant_lora_serving_947.run import evaluate_multitenant_lora_serving_947


class TestEnterpriseMultitenantLoraServing947(unittest.TestCase):
    def test_multitenant_lora_vram_and_savings(self) -> None:
        res = evaluate_multitenant_lora_serving_947()
        self.assertEqual(res["guide_id"], 947)
        self.assertEqual(res["h5_id"], 562)
        target = res["target_shared_slora_pool"]
        self.assertEqual(target["total_weight_memory_gb"], 616)
        self.assertEqual(target["optimized_h200_gpus"], 24)
        self.assertAlmostEqual(target["savings_vs_silos_usd_m"], 6.91, places=2)


if __name__ == "__main__":
    unittest.main()
