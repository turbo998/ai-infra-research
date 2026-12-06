import unittest
from experiments.enterprise_aiops_sre_incident_rca_drain3_causal_topology_agent_sizer.run import (
    evaluate_aiops_sre_rca_sizer,
)


class TestEnterpriseAiopsSreRcaSizer(unittest.TestCase):
    def test_aiops_rca_metrics(self) -> None:
        res = evaluate_aiops_sre_rca_sizer()
        self.assertEqual(res["guide_id"], 827)
        base = res["baseline_raw_log_dump"]
        tgt = res["target_drain3_causal_sre"]
        self.assertEqual(base["aiops_h200_gpus"], 64)
        self.assertEqual(tgt["aiops_h200_gpus"], 8)
        self.assertEqual(tgt["telemetry_tokens_per_incident"], 3400)
        self.assertGreater(tgt["top3_rca_accuracy_pct"], 91.0)
        self.assertAlmostEqual(tgt["three_year_gpu_savings_usd_m"], 4.03, places=2)


if __name__ == "__main__":
    unittest.main()
