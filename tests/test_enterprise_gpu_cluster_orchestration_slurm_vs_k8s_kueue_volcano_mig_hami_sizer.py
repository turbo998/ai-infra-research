import unittest
from experiments.enterprise_gpu_cluster_orchestration_slurm_vs_k8s_kueue_volcano_mig_hami_sizer.run import (
    evaluate_enterprise_gpu_cluster_orchestration_sizer,
)


class TestEnterpriseGpuClusterOrchestrationSizer(unittest.TestCase):
    def test_enterprise_gpu_cluster_orchestration_metrics(self) -> None:
        res = evaluate_enterprise_gpu_cluster_orchestration_sizer()
        self.assertEqual(res["guide_id"], 859)
        base = res["baseline_siloed_static_clusters"]
        tgt = res["target_k8s_kueue_dra_mig_tidal"]
        self.assertEqual(base["total_h200_gpus"], 144)
        self.assertEqual(tgt["total_h200_gpus"], 68)
        self.assertEqual(tgt["gpu_reduction_count"], 76)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 5.47, places=2)


if __name__ == "__main__":
    unittest.main()
