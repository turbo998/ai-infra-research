import unittest
from experiments.enterprise_milestone_725_manufacturing_aoi_pdm_plc_sop_sizer.run import run_model


class TestEnterpriseMilestone725ManufacturingSizer(unittest.TestCase):
    def test_manufacturing_aoi_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 725)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["inline_aoi_latency_ms"], 11.5)
        self.assertEqual(hybrid["defect_escape_rate_pct"], 0.02)
        self.assertEqual(res["factory_metrics"]["mttr_reduction_pct"], 83.6)
        self.assertEqual(res["factory_metrics"]["three_year_savings_pct"], 76.9)


if __name__ == "__main__":
    unittest.main()
