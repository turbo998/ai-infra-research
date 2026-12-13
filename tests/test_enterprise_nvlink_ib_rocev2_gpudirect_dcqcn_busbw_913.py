import unittest
from experiments.enterprise_nvlink_ib_rocev2_gpudirect_dcqcn_busbw_913.run import evaluate_ai_network_fabric_913


class TestEnterpriseAiNetworkFabric913(unittest.TestCase):
    def test_network_fabric_metrics(self) -> None:
        res = evaluate_ai_network_fabric_913()
        self.assertEqual(res["guide_id"], 913)
        self.assertEqual(res["h5_id"], 528)
        self.assertEqual(res["scaleup_vs_scaleout"]["acs_disabled_true_gdr_busbw_gbs"], 46.8)
        self.assertEqual(res["dcqcn_buffer_watermarks"]["ecn_kmin_kb"], 150)
        self.assertAlmostEqual(res["cluster_512gpu_comparison"]["three_year_total_savings_usd_m"], 4.96, places=2)


if __name__ == "__main__":
    unittest.main()
