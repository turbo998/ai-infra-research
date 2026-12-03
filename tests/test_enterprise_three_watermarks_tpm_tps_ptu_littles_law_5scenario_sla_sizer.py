import unittest
from experiments.enterprise_three_watermarks_tpm_tps_ptu_littles_law_5scenario_sla_sizer.run import run_model


class TestEnterpriseThreeWatermarksTpmTpsPtuSizer(unittest.TestCase):
    def test_three_watermarks_and_littles_law(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 743)
        best = res["platforms"][-1]
        self.assertEqual(best["h200_gpus"], 40)
        self.assertEqual(best["sla_goodput_pct"], 99.5)
        self.assertEqual(res["sizing_metrics"]["cot_slot_share_pct"], 58.6)
        self.assertEqual(res["sizing_metrics"]["three_year_savings_vs_ptu_pct"], 65.4)


if __name__ == "__main__":
    unittest.main()
