import unittest
from experiments.enterprise_pd_disaggregation_kv_rdma_dynamo_mooncake_911.run import evaluate_pd_disaggregation_911


class TestEnterprisePdDisaggregation911(unittest.TestCase):
    def test_pd_disaggregation_metrics(self) -> None:
        res = evaluate_pd_disaggregation_911()
        self.assertEqual(res["guide_id"], 911)
        self.assertEqual(res["h5_id"], 526)
        target = res["target_pd_disaggregated"]
        self.assertEqual(target["total_gpus"], 32)
        self.assertEqual(target["p99_itl_ms"], 11.8)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 3.46, places=2)


if __name__ == "__main__":
    unittest.main()
