import unittest
from experiments.enterprise_k8s_kueue_tas_slurm_mig_mps_gpu_sharing_scheduler_sizer.run import (
    evaluate_k8s_kueue_tas_mig_sizer,
)


class TestK8sKueueTasMigSizer(unittest.TestCase):
    def test_kueue_tas_and_mig_metrics(self) -> None:
        res = evaluate_k8s_kueue_tas_mig_sizer()
        self.assertEqual(res["Guide_ID"], "#793")
        self.assertEqual(res["Small_Model_BinPacking_30_Services"]["Hardware_MIG_Fleet_H200"], 6)
        self.assertEqual(res["Small_Model_BinPacking_30_Services"]["MIG_GPU_Reduction_Pct"], 81.2)
        opt_d = res["Cluster_Orchestration_Comparison"]["OptionD_K8s_Kueue_TAS_Tidal_Plus_DRA_MIG"]
        self.assertEqual(opt_d["Total_H200_GPUs"], 168)
        self.assertEqual(opt_d["Three_Year_Net_Savings_USD_M"], 9.45)


if __name__ == "__main__":
    unittest.main()
