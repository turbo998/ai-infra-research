import unittest
from experiments.enterprise_ai_storage_lustre_cpfs_weka_s3_nvme_gds_model_loader_sizer.run import run_model


class TestEnterpriseAiStorageModelLoaderSizer(unittest.TestCase):
    def test_sharded_rdma_loader_and_storage_tco(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["rollout_and_bandwidth"]["recommended_rollout_sec"], 14.2, places=1)
        self.assertAlmostEqual(res["rollout_and_bandwidth"]["speedup_vs_nfs_x"], 302.4, places=1)
        self.assertAlmostEqual(res["rollout_and_bandwidth"]["storage_egress_reduction_pct"], 98.4, places=1)
        self.assertEqual(res["tco_3yr"]["savings_vs_pfs_usd"], 2_520_000.0)
        self.assertAlmostEqual(res["tco_3yr"]["savings_vs_pfs_pct"], 87.5, places=1)


if __name__ == "__main__":
    unittest.main()
