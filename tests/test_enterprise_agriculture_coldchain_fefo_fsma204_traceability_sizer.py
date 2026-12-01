import unittest
from experiments.enterprise_agriculture_coldchain_fefo_fsma204_traceability_sizer.run import run_model


class TestEnterpriseAgricultureColdChainFsma204Sizer(unittest.TestCase):
    def test_coldchain_fefo_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 739)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["perishable_spoilage_reduction_pct"], 41.5)
        self.assertEqual(hybrid["epa_phi_label_violation_pct"], 0.0)
        self.assertEqual(res["food_metrics"]["three_year_savings_pct"], 76.9)


if __name__ == "__main__":
    unittest.main()
