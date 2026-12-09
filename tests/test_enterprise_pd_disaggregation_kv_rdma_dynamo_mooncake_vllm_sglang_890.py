import unittest
from experiments.enterprise_pd_disaggregation_kv_rdma_dynamo_mooncake_vllm_sglang_890.run import evaluate_pd_disaggregation_890


class TestEnterprisePdDisaggregation890(unittest.TestCase):
    def test_pd_disaggregation_metrics(self) -> None:
        res = evaluate_pd_disaggregation_890()
        self.assertEqual(res["guide_id"], 890)
        self.assertEqual(res["h5_id"], 505)
        target = res["target_elastic_flex_pd"]
        self.assertLess(target["p99_itl_ms"], 15.0)
        self.assertLess(target["cluster_kv_rdma_bandwidth_gbs"], 60.0)
        self.assertEqual(target["fleet_h200_gpus"], 32)


if __name__ == "__main__":
    unittest.main()
