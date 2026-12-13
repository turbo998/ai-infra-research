import unittest
from experiments.enterprise_speculative_decoding_mtp_eagle3_pld_alpha_941.run import evaluate_speculative_decoding_alpha_941


class TestEnterpriseSpeculativeDecodingAlpha941(unittest.TestCase):
    def test_speculative_decoding_alpha_and_kv_savings(self) -> None:
        res = evaluate_speculative_decoding_alpha_941()
        self.assertEqual(res["guide_id"], 941)
        self.assertEqual(res["h5_id"], 556)
        target = res["target_speculative_routed"]
        self.assertAlmostEqual(target["weighted_tpot_ms"], 5.8, places=1)
        self.assertEqual(target["optimized_h200_gpus"], 28)
        self.assertAlmostEqual(target["savings_usd_m"], 2.59, places=2)


if __name__ == "__main__":
    unittest.main()
