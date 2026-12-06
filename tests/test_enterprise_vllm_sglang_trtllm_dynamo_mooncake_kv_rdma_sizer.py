import unittest
from experiments.enterprise_vllm_sglang_trtllm_dynamo_mooncake_kv_rdma_sizer.run import run_model


class TestEnterpriseVllmSglangDynamoMooncakeKvSizer(unittest.TestCase):
    def test_pd_kv_bandwidth_and_fleet_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["kv_bandwidth_and_latency"]["uncached_kv_bw_gbps"], 512.0, places=1)
        self.assertAlmostEqual(res["kv_bandwidth_and_latency"]["bw_reduction_pct"], 96.5, places=1)
        self.assertEqual(res["fleet_and_tco"]["colocated_h200_gpus"], 64)
        self.assertEqual(res["fleet_and_tco"]["recommended_total_h200_gpus"], 24)
        self.assertEqual(res["fleet_and_tco"]["savings_vs_colocated_usd"], 3_150_000.0)


if __name__ == "__main__":
    unittest.main()
