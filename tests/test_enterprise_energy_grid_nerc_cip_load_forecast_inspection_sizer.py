import unittest
from experiments.enterprise_energy_grid_nerc_cip_load_forecast_inspection_sizer.run import run_model


class TestEnterpriseEnergyGridNercCipSizer(unittest.TestCase):
    def test_energy_grid_metrics(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 723)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["renewable_load_mape_pct"], 1.8)
        self.assertEqual(hybrid["saidi_outage_reduction_pct"], 38.4)
        self.assertEqual(res["grid_metrics"]["three_year_savings_pct"], 76.2)


if __name__ == "__main__":
    unittest.main()
