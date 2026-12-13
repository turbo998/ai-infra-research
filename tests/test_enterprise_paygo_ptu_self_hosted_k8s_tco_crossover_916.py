import unittest
from experiments.enterprise_paygo_ptu_self_hosted_k8s_tco_crossover_916.run import evaluate_paygo_ptu_k8s_tco_916


class TestEnterprisePaygoPtuK8sTco916(unittest.TestCase):
    def test_tco_crossovers(self) -> None:
        res = evaluate_paygo_ptu_k8s_tco_916()
        self.assertEqual(res["guide_id"], 916)
        self.assertEqual(res["h5_id"], 531)
        self.assertEqual(res["crossover_thresholds"]["paygo_to_ptu_utilization_pct"], 26.0)
        self.assertEqual(res["workload_600qps_comparison"]["hybrid_24gpu_baseload_plus_paygo_spillover_3yr_tco_usd_m"], 2.28)
        self.assertAlmostEqual(res["workload_600qps_comparison"]["savings_vs_peak_k8s_usd_m"], 3.24, places=2)


if __name__ == "__main__":
    unittest.main()
