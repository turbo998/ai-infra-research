import unittest
from experiments.enterprise_test_time_compute_long_cot_prm_cascade_router_sizer.run import (
    evaluate_ttc_prm_cascade_router_sizer,
)


class TestTtcPrmCascadeRouterSizer(unittest.TestCase):
    def test_ttc_router_metrics(self) -> None:
        res = evaluate_ttc_prm_cascade_router_sizer()
        self.assertEqual(res["Guide_ID"], "#806")
        opt_d = res["Policy_Comparison"]["OptionD_3Tier_Router_Plus_Budgets_Plus_PRM_EarlyStop"]
        self.assertEqual(opt_d["Mean_Total_Output_Tokens"], 1080)
        self.assertEqual(opt_d["Output_Token_Reduction_Pct"], 80.0)
        self.assertEqual(opt_d["Fleet_H200_GPUs"], 40)
        self.assertEqual(opt_d["Three_Year_Savings_USD_M"], 11.97)


if __name__ == "__main__":
    unittest.main()
