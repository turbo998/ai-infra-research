import unittest
from experiments.enterprise_azure_nd_gb200_h200_aws_p5e_maas_ptu_tco_948.run import evaluate_cloud_vm_sku_maas_948


class TestEnterpriseCloudVmSkuMaas948(unittest.TestCase):
    def test_cloud_sku_tco_and_token_cost(self) -> None:
        res = evaluate_cloud_vm_sku_maas_948()
        self.assertEqual(res["guide_id"], 948)
        self.assertEqual(res["h5_id"], 563)
        self.assertAlmostEqual(res["skus"]["nd_h200_v5_p5en"]["savings_vs_h100_usd_m"], 3.62, places=2)
        self.assertAlmostEqual(res["skus"]["nd_gb200_v6_p6"]["savings_vs_h100_usd_m"], 6.30, places=2)


if __name__ == "__main__":
    unittest.main()
