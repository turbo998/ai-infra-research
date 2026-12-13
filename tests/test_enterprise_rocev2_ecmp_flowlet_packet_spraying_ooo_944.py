import unittest
from experiments.enterprise_rocev2_ecmp_flowlet_packet_spraying_ooo_944.run import evaluate_rocev2_load_balancing_944


class TestEnterpriseRocev2LoadBalancing944(unittest.TestCase):
    def test_rocev2_packet_spraying_and_ooo_metrics(self) -> None:
        res = evaluate_rocev2_load_balancing_944()
        self.assertEqual(res["guide_id"], 944)
        self.assertEqual(res["h5_id"], 559)
        self.assertAlmostEqual(res["modes"]["packet_spraying_ooo_rdma"]["busbw_gbps"], 47.2, places=1)
        self.assertEqual(res["summary"]["reclaimed_h200_gpus_at_512"], 64)
        self.assertAlmostEqual(res["summary"]["reclaimed_compute_value_usd_m"], 4.61, places=2)


if __name__ == "__main__":
    unittest.main()
