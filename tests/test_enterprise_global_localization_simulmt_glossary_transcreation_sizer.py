import unittest
from experiments.enterprise_global_localization_simulmt_glossary_transcreation_sizer.run import run_model


class TestEnterpriseGlobalLocalizationSimulmtSizer(unittest.TestCase):
    def test_localization_metrics(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 719)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["simulmt_ear_to_voice_lag_ms"], 620.0)
        self.assertEqual(hybrid["ui_placeholder_corruption_pct"], 0.0)
        self.assertEqual(res["localization_metrics"]["three_year_savings_pct"], 79.2)


if __name__ == "__main__":
    unittest.main()
