import unittest
from experiments.enterprise_gpu_cluster_burnin_sdc_straggler_grey_failure_auto_remediation_sizer.run import (
    evaluate_cluster_burnin_sdc_straggler_sizer,
)


class TestClusterBurninSdcStragglerSizer(unittest.TestCase):
    def test_auto_remediation_goodput(self) -> None:
        res = evaluate_cluster_burnin_sdc_straggler_sizer()
        self.assertEqual(res["Guide_ID"], "#799")
        opt_d = res["Remediation_Comparison"][
            "OptionD_3Gate_BurnIn_eBPF_Skew_CanarySDC_28s_AutoHeal"
        ]
        self.assertEqual(opt_d["Total_MTTR_Seconds"], 28.0)
        self.assertEqual(opt_d["Goodput_Pct"], 96.4)
        self.assertEqual(opt_d["Recovered_GPUs_vs_Manual"], 195.6)
        self.assertEqual(opt_d["Three_Year_Net_Reclaimed_Value_USD_M"], 14.142)


if __name__ == "__main__":
    unittest.main()
