import unittest
from experiments.enterprise_heterogeneous_gpu_pd_h100_b200_h200_mi325x_nixl_921.run import evaluate_heterogeneous_gpu_pd_921


class TestEnterpriseHeterogeneousGpuPd921(unittest.TestCase):
    def test_heterogeneous_pd_metrics(self) -> None:
        res = evaluate_heterogeneous_gpu_pd_921()
        self.assertEqual(res["guide_id"], 921)
        self.assertEqual(res["h5_id"], 536)
        w = res["workload_700qps_16k"]
        self.assertEqual(w["new_h200_purchase_reduction_pct"], 80.0)
        self.assertAlmostEqual(w["three_year_savings_usd_m"], 3.52, places=2)


if __name__ == "__main__":
    unittest.main()
