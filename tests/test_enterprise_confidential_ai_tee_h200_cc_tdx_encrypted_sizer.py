import unittest
from experiments.enterprise_confidential_ai_tee_h200_cc_tdx_encrypted_sizer.run import run_model


class TestEnterpriseConfidentialAiTeeSizer(unittest.TestCase):
    def test_confidential_ai_tee_tuning_and_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["tee_pcie_optimization"]["pcie_payload_reduction_pct"], 99.998, places=3)
        self.assertAlmostEqual(res["tee_pcie_optimization"]["tuned_cc_overhead_pct"], 5.8, places=1)
        self.assertEqual(res["fleet_and_tco"]["naive_cc_h200_gpus"], 48)
        self.assertEqual(res["fleet_and_tco"]["tuned_cc_h200_gpus"], 32)
        self.assertEqual(res["fleet_and_tco"]["net_3yr_savings_usd"], 1_260_000.0)


if __name__ == "__main__":
    unittest.main()
