import unittest
from experiments.enterprise_ai_network_scaleup_scaleout_rocev2_busbw_933.run import evaluate_ai_network_busbw_933


class TestEnterpriseAiNetworkBusbw933(unittest.TestCase):
    def test_ai_network_pix_and_busbw_metrics(self) -> None:
        res = evaluate_ai_network_busbw_933()
        self.assertEqual(res["guide_id"], 933)
        self.assertEqual(res["h5_id"], 548)
        target = res["target_2tier_rail_rocev2_pix"]
        self.assertAlmostEqual(target["measured_busbw_gbps"], 46.80, places=2)
        self.assertLess(target["ecn_kmin_kb"], target["ecn_kmax_kb"])
        self.assertLess(target["ecn_kmax_kb"], target["pfc_xoff_kb"])
        self.assertAlmostEqual(target["total_3yr_value_usd_m"], 4.96, places=2)


if __name__ == "__main__":
    unittest.main()
