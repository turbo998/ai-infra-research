import unittest
from experiments.enterprise_hgx_vs_multinode_rdma_vs_gb200_nvl72_dlc_imex_924.run import evaluate_hgx_vs_nvl72_dlc_924


class TestEnterpriseHgxVsNvl72Dlc924(unittest.TestCase):
    def test_nvl72_and_dlc_metrics(self) -> None:
        res = evaluate_hgx_vs_nvl72_dlc_924()
        self.assertEqual(res["guide_id"], 924)
        self.assertEqual(res["h5_id"], 539)
        w = res["workload_1200qps_671b_moe"]
        self.assertEqual(w["nvl72_gb200_required_gpus"], 36)
        self.assertEqual(w["dlc_mandatory_rack_power_threshold_kw"], 45.0)
        self.assertAlmostEqual(w["three_year_savings_usd_m"], 5.60, places=2)


if __name__ == "__main__":
    unittest.main()
