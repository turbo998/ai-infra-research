import unittest
from experiments.enterprise_public_sector_sovereign_govai_fedramp_openfisca_sizer.run import run_model


class TestEnterprisePublicSectorGovAiSizer(unittest.TestCase):
    def test_govai_backlog_and_tco(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 729)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["statutory_eligibility_error_pct"], 0.0)
        self.assertEqual(res["gov_metrics"]["backlog_reduction_pct"], 91.4)
        self.assertEqual(res["gov_metrics"]["three_year_savings_pct"], 76.5)


if __name__ == "__main__":
    unittest.main()
