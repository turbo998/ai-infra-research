import unittest
from experiments.enterprise_airgapped_sovereign_ai_factory_offline_registry_ops_sizer.run import (
    evaluate_airgapped_sovereign_factory_sizer,
)


class TestEnterpriseAirgappedSovereignFactorySizer(unittest.TestCase):
    def test_airgapped_factory_metrics(self) -> None:
        res = evaluate_airgapped_sovereign_factory_sizer()
        self.assertEqual(res["guide_id"], 833)
        base = res["baseline_manual_sneakernet"]
        tgt = res["target_hermetic_oci_diode"]
        self.assertEqual(base["total_provisioned_h200_gpus"], 96)
        self.assertEqual(tgt["total_provisioned_h200_gpus"], 64)
        self.assertEqual(tgt["first_attempt_deploy_success_pct"], 100.0)
        self.assertAlmostEqual(tgt["three_year_savings_usd_m"], 4.25, places=2)


if __name__ == "__main__":
    unittest.main()
