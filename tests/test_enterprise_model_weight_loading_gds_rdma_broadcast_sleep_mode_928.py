import unittest
from experiments.enterprise_model_weight_loading_gds_rdma_broadcast_sleep_mode_928.run import evaluate_model_weight_loading_coldstart_928


class TestEnterpriseModelWeightLoadingColdstart928(unittest.TestCase):
    def test_coldstart_and_sleep_mode_metrics(self) -> None:
        res = evaluate_model_weight_loading_coldstart_928()
        self.assertEqual(res["guide_id"], 928)
        self.assertEqual(res["h5_id"], 543)
        target = res["target_gds_rdma_and_sleep_mode"]
        self.assertEqual(target["gds_rdma_cold_start_sec"], 6.8)
        self.assertEqual(target["vllm_dram_sleep_wake_sec"], 2.4)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 2.31, places=2)


if __name__ == "__main__":
    unittest.main()
