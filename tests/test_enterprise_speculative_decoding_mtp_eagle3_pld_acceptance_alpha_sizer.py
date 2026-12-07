import unittest
from experiments.enterprise_speculative_decoding_mtp_eagle3_pld_acceptance_alpha_sizer.run import (
    evaluate_speculative_decoding_alpha_sizer,
)


class TestEnterpriseSpeculativeDecodingAlphaSizer(unittest.TestCase):
    def test_speculative_decoding_alpha_metrics(self) -> None:
        res = evaluate_speculative_decoding_alpha_sizer()
        self.assertEqual(res["guide_id"], 849)
        base = res["baseline_standard_autoregressive_and_naive_draft"]
        tgt = res["target_workload_routed_mtp_eagle3_pld"]
        self.assertEqual(base["total_h200_gpus"], 64)
        self.assertEqual(tgt["total_h200_gpus"], 28)
        self.assertEqual(tgt["blended_p99_tpot_ms"], 5.8)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 2.59, places=2)


if __name__ == "__main__":
    unittest.main()
