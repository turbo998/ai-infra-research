import unittest
from experiments.enterprise_real_estate_bms_hvac_mpc_lease_abstraction_sizer.run import run_model


class TestEnterpriseRealEstateBmsLeaseSizer(unittest.TestCase):
    def test_real_estate_hvac_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 734)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["hvac_energy_reduction_pct"], 21.8)
        self.assertEqual(hybrid["cpi_escalation_math_error_pct"], 0.0)
        self.assertEqual(res["re_metrics"]["three_year_software_savings_pct"], 78.4)


if __name__ == "__main__":
    unittest.main()
