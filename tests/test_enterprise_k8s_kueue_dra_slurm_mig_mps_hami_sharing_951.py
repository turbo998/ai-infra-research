import unittest
from experiments.enterprise_k8s_kueue_dra_slurm_mig_mps_hami_sharing_951.run import evaluate_k8s_kueue_mig_sharing_951


class TestEnterpriseK8sKueueMigSharing951(unittest.TestCase):
    def test_kueue_and_mig_consolidation(self) -> None:
        res = evaluate_k8s_kueue_mig_sharing_951()
        self.assertEqual(res["guide_id"], 951)
        self.assertEqual(res["h5_id"], 566)
        target = res["target_unified_kueue_mig"]
        self.assertEqual(target["total_h200_gpus"], 68)
        self.assertEqual(target["mig_blast_radius_pct"], 0.0)
        self.assertAlmostEqual(target["savings_usd_m"], 5.47, places=2)


if __name__ == "__main__":
    unittest.main()
