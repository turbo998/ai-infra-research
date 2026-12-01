import unittest
from experiments.enterprise_global_logistics_customs_hts_tariff_rerouting_sizer.run import run_model


class TestEnterpriseGlobalLogisticsCustomsSizer(unittest.TestCase):
    def test_customs_hts_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 737)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["hts_10digit_accuracy_pct"], 98.9)
        self.assertEqual(hybrid["denied_party_false_negative_pct"], 0.0)
        self.assertEqual(res["logistics_metrics"]["three_year_savings_pct"], 78.0)


if __name__ == "__main__":
    unittest.main()
