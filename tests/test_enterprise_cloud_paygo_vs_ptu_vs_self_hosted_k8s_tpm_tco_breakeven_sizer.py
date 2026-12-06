import unittest
from experiments.enterprise_cloud_paygo_vs_ptu_vs_self_hosted_k8s_tpm_tco_breakeven_sizer.run import (
    evaluate_paygo_ptu_self_hosted_tco,
)


class TestCloudPaygoPtuSelfHostedSizer(unittest.TestCase):
    def test_tco_breakeven_zones(self) -> None:
        res = evaluate_paygo_ptu_self_hosted_tco()
        self.assertEqual(res["Guide_ID"], "#791")
        self.assertEqual(res["Workload_6B_Mo"]["Full_Peak_PTUs"], 180)
        self.assertEqual(res["Workload_6B_Mo"]["P60_Base_PTUs"], 95)
        self.assertLess(
            res["TCO_3Yr_6B_Mo_USD_M"]["Hybrid_P60_PTU_Plus_PAYGO"],
            res["TCO_3Yr_6B_Mo_USD_M"]["Self_Hosted_16xH200_Plus_SRE"],
        )
        self.assertEqual(res["TCO_3Yr_15B_Mo_USD_M"]["Self_Hosted_Savings_vs_PAYGO_Pct"], 64.3)
        self.assertEqual(res["BreakEven_Thresholds_Tokens_Per_Month_B"]["Zone3_Self_Hosted_K8s_Min_B"], 8.5)


if __name__ == "__main__":
    unittest.main()
