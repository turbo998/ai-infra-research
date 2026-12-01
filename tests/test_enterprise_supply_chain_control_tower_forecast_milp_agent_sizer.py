import unittest
from experiments.enterprise_supply_chain_control_tower_forecast_milp_agent_sizer.run import run_model


class TestEnterpriseSupplyChainControlTowerSizer(unittest.TestCase):
    def test_supply_chain_wape_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 714)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["forecast_wape_error_pct"], 11.2)
        self.assertEqual(hybrid["constraint_violation_pct"], 0.0)
        self.assertEqual(res["sizing_summary"]["replan_speedup_x"], 40.0)
        self.assertEqual(res["sizing_summary"]["three_year_savings_pct"], 76.4)


if __name__ == "__main__":
    unittest.main()
