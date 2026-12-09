import unittest
from experiments.enterprise_hgx_vs_multinode_rdma_vs_gb200_nvl72_dlc_899.run import evaluate_hgx_vs_nvl72_899


class TestEnterpriseHgxVsNvl72899(unittest.TestCase):
    def test_nvl72_alltoall_and_tco(self) -> None:
        res = evaluate_hgx_vs_nvl72_899()
        self.assertEqual(res["guide_id"], 899)
        self.assertEqual(res["h5_id"], 514)
        target = res["target_gb200_nvl72_dlc"]
        self.assertEqual(target["moe_alltoall_us"], 34.0)
        self.assertEqual(target["fleet_gb200_gpus"], 36)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 5.60, places=2)


if __name__ == "__main__":
    unittest.main()
