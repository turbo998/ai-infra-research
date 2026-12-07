import unittest
from experiments.enterprise_hgx_h200_b200_vs_multinode_rdma_vs_gb200_nvl72_dlc_tco_sizer.run import (
    evaluate_hgx_vs_multinode_rdma_vs_nvl72_sizer,
)


class TestEnterpriseHgxVsMultinodeVsNvl72Sizer(unittest.TestCase):
    def test_nvl72_vs_multinode_metrics(self) -> None:
        res = evaluate_hgx_vs_multinode_rdma_vs_nvl72_sizer()
        self.assertEqual(res["guide_id"], 854)
        base = res["baseline_multinode_rdma_h200"]
        tgt = res["target_rack_scale_gb200_nvl72_dlc"]
        self.assertEqual(base["total_gpus"], 128)
        self.assertEqual(tgt["total_gpus"], 36)
        self.assertEqual(tgt["p99_itl_ms"], 6.8)
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 5.60, places=2)


if __name__ == "__main__":
    unittest.main()
