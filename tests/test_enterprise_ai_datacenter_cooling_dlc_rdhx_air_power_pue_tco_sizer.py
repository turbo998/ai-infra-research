import unittest
from experiments.enterprise_ai_datacenter_cooling_dlc_rdhx_air_power_pue_tco_sizer.run import (
    evaluate_datacenter_cooling_pue_sizer,
)


class TestDatacenterCoolingPueSizer(unittest.TestCase):
    def test_cooling_pue_and_tco(self) -> None:
        res = evaluate_datacenter_cooling_pue_sizer()
        self.assertEqual(res["Guide_ID"], "#802")
        dlc = res["Cooling_Comparison"]["OptionD_ColdPlate_DLC_82kW_8Racks"]
        self.assertEqual(dlc["Racks_Count"], 8)
        self.assertEqual(dlc["PUE"], 1.12)
        self.assertEqual(dlc["Savings_vs_DeRated_Air_USD_M"], 2.878)
        self.assertEqual(dlc["Savings_vs_DeRated_Air_Pct"], 49.6)


if __name__ == "__main__":
    unittest.main()
