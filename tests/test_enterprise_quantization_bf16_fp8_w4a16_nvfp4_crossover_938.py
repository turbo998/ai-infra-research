import unittest
from experiments.enterprise_quantization_bf16_fp8_w4a16_nvfp4_crossover_938.run import evaluate_quantization_crossover_938


class TestEnterpriseQuantizationCrossover938(unittest.TestCase):
    def test_quantization_crossover_metrics(self) -> None:
        res = evaluate_quantization_crossover_938()
        self.assertEqual(res["guide_id"], 938)
        self.assertEqual(res["h5_id"], 553)
        self.assertEqual(res["crossover_summary"]["dequantization_crossover_batch"], 24)
        self.assertGreater(res["formats"]["block_fp8_w8a8"]["b64_tok_s_gpu"], res["formats"]["w4a16_awq"]["b64_tok_s_gpu"])
        self.assertAlmostEqual(res["crossover_summary"]["nvfp4_savings_vs_bf16_usd_m"], 6.48, places=2)


if __name__ == "__main__":
    unittest.main()
