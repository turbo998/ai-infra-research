import unittest
from experiments.enterprise_semiconductor_eda_rtl_verilog_uvm_formal_sizer.run import run_model


class TestEnterpriseSemiconductorEdaRtlSizer(unittest.TestCase):
    def test_eda_rtl_formal_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 738)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["synthesizable_rtl_pass1_pct"], 94.6)
        self.assertEqual(hybrid["cdc_latch_lint_violation_pct"], 0.0)
        self.assertEqual(res["eda_metrics"]["three_year_savings_pct"], 79.4)


if __name__ == "__main__":
    unittest.main()
