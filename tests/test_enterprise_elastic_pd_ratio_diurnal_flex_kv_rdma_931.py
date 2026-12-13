import unittest
from experiments.enterprise_elastic_pd_ratio_diurnal_flex_kv_rdma_931.run import evaluate_elastic_pd_diurnal_931


class TestEnterpriseElasticPdDiurnal931(unittest.TestCase):
    def test_elastic_pd_diurnal_metrics(self) -> None:
        res = evaluate_elastic_pd_diurnal_931()
        self.assertEqual(res["guide_id"], 931)
        self.assertEqual(res["h5_id"], 546)
        target = res["target_elastic_flex_pd"]
        self.assertEqual(target["total_h200_gpus"], 32)
        self.assertAlmostEqual(target["p99_itl_ms"], 11.4, places=1)
        self.assertAlmostEqual(target["cluster_kv_rdma_bw_gbps"], 35.1, places=1)
        self.assertAlmostEqual(target["savings_vs_static_pd_usd_m"], 2.30, places=2)


if __name__ == "__main__":
    unittest.main()
