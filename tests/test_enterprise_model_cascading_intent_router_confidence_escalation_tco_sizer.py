import unittest
from experiments.enterprise_model_cascading_intent_router_confidence_escalation_tco_sizer.run import (
    evaluate_enterprise_model_cascading_sizer,
)


class TestEnterpriseModelCascadingSizer(unittest.TestCase):
    def test_enterprise_model_cascading_metrics(self) -> None:
        res = evaluate_enterprise_model_cascading_sizer()
        self.assertEqual(res["guide_id"], 866)
        base = res["baseline_monolithic_671b_all_traffic"]
        tgt = res["target_three_tier_confidence_cascade"]
        self.assertEqual(base["h200_gpus"], 96)
        self.assertEqual(tgt["total_gpus"], 24)
        self.assertEqual(tgt["weighted_avg_e2el_ms"], 580.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 5.37, places=2)


if __name__ == "__main__":
    unittest.main()
