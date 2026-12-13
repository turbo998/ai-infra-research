import unittest
from experiments.enterprise_gpu_serverless_coldstart_rdma_broadcast_963.run import evaluate_gpu_coldstart_rdma_963


class TestEnterpriseGpuServerlessColdstart963(unittest.TestCase):
    def test_rdma_broadcast_coldstart_and_buffer_savings(self) -> None:
        res = evaluate_gpu_coldstart_rdma_963()
        self.assertEqual(res["guide_id"], 963)
        self.assertEqual(res["h5_id"], 578)
        target = res["target_rdma_broadcast_and_criu"]
        self.assertAlmostEqual(target["rdma_scaleout_total_s"], 3.8, places=1)
        self.assertEqual(target["warm_idle_buffer_h200_gpus"], 4)
        self.assertAlmostEqual(target["savings_usd_m"], 1.44, places=2)


if __name__ == "__main__":
    unittest.main()
