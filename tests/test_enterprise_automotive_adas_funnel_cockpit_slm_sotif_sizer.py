import unittest
from experiments.enterprise_automotive_adas_funnel_cockpit_slm_sotif_sizer.run import run_model


class TestEnterpriseAutomotiveAdasCockpitSizer(unittest.TestCase):
    def test_automotive_funnel_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 731)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["cockpit_voice_p99_ms"], 185.0)
        self.assertEqual(hybrid["offline_tunnel_availability_pct"], 100.0)
        self.assertEqual(res["auto_metrics"]["three_year_savings_pct"], 86.4)


if __name__ == "__main__":
    unittest.main()
