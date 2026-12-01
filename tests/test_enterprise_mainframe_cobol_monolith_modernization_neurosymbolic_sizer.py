import unittest
from experiments.enterprise_mainframe_cobol_monolith_modernization_neurosymbolic_sizer.run import run_model


class TestEnterpriseMainframeModernizationSizer(unittest.TestCase):
    def test_mainframe_equivalence_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 718)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["comp3_decimal_rounding_drift_pct"], 0.0)
        self.assertEqual(hybrid["bit_exact_functional_equivalence_pct"], 99.4)
        self.assertEqual(res["modernization_metrics"]["schedule_speedup_x"], 3.79)
        self.assertEqual(res["modernization_metrics"]["three_year_savings_pct"], 75.8)


if __name__ == "__main__":
    unittest.main()
