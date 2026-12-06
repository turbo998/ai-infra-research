import unittest
from experiments.enterprise_legacy_code_modernization_cobol_java_ast_verification_factory_sizer.run import (
    evaluate_legacy_code_modernization_sizer,
)


class TestEnterpriseLegacyCodeModernizationSizer(unittest.TestCase):
    def test_modernization_factory_metrics(self) -> None:
        res = evaluate_legacy_code_modernization_sizer()
        self.assertEqual(res["guide_id"], 824)
        base = res["baseline_naive_direct_translation"]
        tgt = res["target_pdg_differential_factory"]
        self.assertEqual(base["total_h200_gpus"], 96)
        self.assertEqual(tgt["total_h200_gpus"], 24)
        self.assertGreater(tgt["functional_equivalence_pct"], 96.0)
        self.assertEqual(tgt["decimal_precision_drift_pct"], 0.0)
        self.assertAlmostEqual(tgt["three_year_gpu_savings_usd_m"], 5.18, places=2)


if __name__ == "__main__":
    unittest.main()
