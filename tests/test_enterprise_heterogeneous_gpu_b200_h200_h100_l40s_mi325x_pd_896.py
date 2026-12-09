import unittest
from experiments.enterprise_heterogeneous_gpu_b200_h200_h100_l40s_mi325x_pd_896.run import evaluate_heterogeneous_gpu_896


class TestEnterpriseHeterogeneousGpu896(unittest.TestCase):
    def test_heterogeneous_pd_and_mi325x_kv(self) -> None:
        res = evaluate_heterogeneous_gpu_896()
        self.assertEqual(res["guide_id"], 896)
        self.assertEqual(res["h5_id"], 511)
        self.assertEqual(res["single_node_671b_free_kv_gb"]["8x_mi325x_2048gb"], 1055)
        target = res["target_cross_gen_h100_prefill_h200_decode"]
        self.assertEqual(target["new_h200_gpus_purchased"], 16)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 3.52, places=2)


if __name__ == "__main__":
    unittest.main()
