import unittest
from experiments.enterprise_telecom_5g_noc_alarm_gnn_field_dispatch_sizer.run import run_model


class TestEnterpriseTelecom5gNocFieldDispatchSizer(unittest.TestCase):
    def test_telco_alarm_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 722)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["first_time_fix_rate_pct"], 92.8)
        self.assertEqual(hybrid["truck_roll_reduction_pct"], 31.5)
        self.assertEqual(res["telco_metrics"]["three_year_savings_pct"], 77.8)


if __name__ == "__main__":
    unittest.main()
