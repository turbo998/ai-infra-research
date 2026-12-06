import unittest
from experiments.enterprise_ai_governance_eu_ai_act_nist_rmf_model_bom_drift_audit_sizer.run import (
    evaluate_ai_governance_sizer,
)


class TestEnterpriseAiGovernanceSizer(unittest.TestCase):
    def test_governance_metrics(self) -> None:
        res = evaluate_ai_governance_sizer()
        self.assertEqual(res["guide_id"], 829)
        base = res["baseline_manual_governance"]
        tgt = res["target_policy_as_code"]
        self.assertEqual(base["dedicated_h200_gpus"], 32)
        self.assertEqual(tgt["dedicated_h200_gpus"], 4)
        self.assertEqual(tgt["cryptographic_lineage_pct"], 100.0)
        self.assertAlmostEqual(tgt["three_year_total_savings_usd_m"], 4.52, places=2)


if __name__ == "__main__":
    unittest.main()
