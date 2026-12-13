import unittest
from experiments.enterprise_structured_output_xgrammar_llguidance_974.run import evaluate_structured_output_xgrammar_974


class TestEnterpriseStructuredOutputXgrammar974(unittest.TestCase):
    def test_xgrammar_validity_and_retry_elimination(self) -> None:
        res = evaluate_structured_output_xgrammar_974()
        self.assertEqual(res["guide_id"], 974)
        self.assertEqual(res["h5_id"], 589)
        target = res["target_xgrammar_llguidance"]
        self.assertAlmostEqual(target["first_pass_valid_json_pct"], 100.0, places=1)
        self.assertEqual(target["optimized_h200_gpus"], 24)
        self.assertAlmostEqual(target["savings_usd_m"], 0.58, places=2)


if __name__ == "__main__":
    unittest.main()
