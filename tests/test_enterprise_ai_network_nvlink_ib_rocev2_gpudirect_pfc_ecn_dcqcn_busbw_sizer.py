import unittest
from experiments.enterprise_ai_network_nvlink_ib_rocev2_gpudirect_pfc_ecn_dcqcn_busbw_sizer.run import (
    evaluate_ai_network_nvlink_ib_rocev2_sizer,
)


class TestEnterpriseAiNetworkNvlinkIbRocev2Sizer(unittest.TestCase):
    def test_ai_network_sizer_metrics(self) -> None:
        res = evaluate_ai_network_nvlink_ib_rocev2_sizer()
        self.assertEqual(res["guide_id"], 839)
        base = res["baseline_untuned_ecmp_rocev2"]
        tgt = res["target_rail_spraying_dcqcn_rocev2"]
        self.assertEqual(base["nccl_allreduce_busbw_gb_s"], 26.5)
        self.assertEqual(tgt["nccl_allreduce_busbw_gb_s"], 46.6)
        self.assertLess(tgt["ecn_k_min_kb"], tgt["pfc_xoff_headroom_kb"])
        self.assertAlmostEqual(tgt["network_bom_savings_vs_ib_usd_m"], 2.84, places=2)


if __name__ == "__main__":
    unittest.main()
