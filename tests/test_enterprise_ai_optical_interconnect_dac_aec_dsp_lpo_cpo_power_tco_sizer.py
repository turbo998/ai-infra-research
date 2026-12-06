import unittest
from experiments.enterprise_ai_optical_interconnect_dac_aec_dsp_lpo_cpo_power_tco_sizer.run import (
    evaluate_optical_copper_interconnect_sizer,
)


class TestOpticalCopperInterconnectSizer(unittest.TestCase):
    def test_optical_copper_hybrid_savings(self) -> None:
        res = evaluate_optical_copper_interconnect_sizer()
        self.assertEqual(res["Guide_ID"], "#812")
        opt_d = res["Interconnect_Comparison"]["OptionD_4Tier_DAC_AEC_LPO_DSP_Hybrid"]
        self.assertEqual(opt_d["BOM_Reduction_Pct"], 69.1)
        self.assertEqual(opt_d["Power_Reduction_Pct"], 68.4)
        self.assertEqual(opt_d["Three_Year_Net_Savings_USD_M"], 3.487)
        self.assertEqual(opt_d["TCO_Reduction_Pct"], 73.0)


if __name__ == "__main__":
    unittest.main()
