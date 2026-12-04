import unittest
from experiments.enterprise_k8s_gpu_autoscaling_keda_rdma_coldstart_sizer.run import run_model


class TestEnterpriseK8sGPUAutoscalingColdStart764(unittest.TestCase):
    def test_k8s_autoscaling_coldstart_764(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 764)
        best = res["options"][-1]
        self.assertEqual(best["cold_start_s"], 5.5)
        self.assertEqual(best["effective_online_h200_gpus"], 40)
        self.assertEqual(res["summary"]["online_gpu_reduction_pct"], 37.5)
        self.assertEqual(res["summary"]["three_year_savings_vs_legacy_usd"], 1_565_856)


if __name__ == "__main__":
    unittest.main()
