import unittest
from experiments.enterprise_speculative_decoding_mtp_eagle3_draft_batch_breakeven_sizer.run import run_model


class TestEnterpriseSpeculativeDecodingBreakEvenSizer(unittest.TestCase):
    def test_speculative_speedup_and_fleet_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["roofline_speculative_math"]["accepted_tokens_per_step"], 2.48, places=2)
        self.assertAlmostEqual(res["roofline_speculative_math"]["b20_speedup_x"], 2.21, places=2)
        self.assertEqual(res["roofline_speculative_math"]["critical_breakeven_batch"], 36)
        self.assertEqual(res["fleet_and_tco"]["non_spec_h200_gpus"], 64)
        self.assertEqual(res["fleet_and_tco"]["dynamic_mtp_eagle3_h200_gpus"], 32)
        self.assertEqual(res["fleet_and_tco"]["net_3yr_savings_usd"], 2_520_000.0)


if __name__ == "__main__":
    unittest.main()
