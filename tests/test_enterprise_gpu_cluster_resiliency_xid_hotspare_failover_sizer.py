import unittest
from experiments.enterprise_gpu_cluster_resiliency_xid_hotspare_failover_sizer.run import run_model


class TestEnterpriseGpuClusterResiliencySizer(unittest.TestCase):
    def test_resiliency_mttr_and_redundancy_tco(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["resiliency_metrics"]["mttr_speedup_x"], 787.5, places=1)
        self.assertAlmostEqual(res["resiliency_metrics"]["recommended_sla_availability_pct"], 99.992, places=3)
        self.assertEqual(res["redundancy_sizing_and_tco"]["warm_standby_h200_gpus"], 16)
        self.assertAlmostEqual(res["redundancy_sizing_and_tco"]["warm_standby_overhead_pct"], 6.25, places=2)
        self.assertEqual(res["redundancy_sizing_and_tco"]["net_3yr_redundancy_savings_usd"], 18_900_000.0)


if __name__ == "__main__":
    unittest.main()
