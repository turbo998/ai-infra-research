import unittest
from experiments.enterprise_ai_fabric_nvlink_ib_rocev2_gpudirect_dcqcn_busbw_892.run import evaluate_ai_fabric_892


class TestEnterpriseAiFabric892(unittest.TestCase):
    def test_fabric_busbw_and_headroom(self) -> None:
        res = evaluate_ai_fabric_892()
        self.assertEqual(res["guide_id"], 892)
        self.assertEqual(res["h5_id"], 507)
        target = res["target_8rail_rocev2_pix_pxn"]
        self.assertAlmostEqual(target["allreduce_busbw_gbs"], 46.80, places=2)
        self.assertAlmostEqual(target["min_pfc_headroom_kb"], 184.2, places=1)
        self.assertEqual(target["pfc_deadlock_rate_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
