import unittest
from experiments.enterprise_tpm_tps_ptu_littles_law_sla_metrics_915.run import evaluate_tpm_tps_sla_metrics_915


class TestEnterpriseTpmTpsSlaMetrics915(unittest.TestCase):
    def test_tpm_tps_and_littles_law(self) -> None:
        res = evaluate_tpm_tps_sla_metrics_915()
        self.assertEqual(res["guide_id"], 915)
        self.assertEqual(res["h5_id"], 530)
        self.assertEqual(res["workload_example"]["cluster_total_tpm"], 82944000)
        self.assertEqual(res["goodput_and_tco_impact"]["sla_paced_goodput_pct"], 99.6)
        self.assertAlmostEqual(res["goodput_and_tco_impact"]["three_year_savings_usd_m"], 3.16, places=2)


if __name__ == "__main__":
    unittest.main()
