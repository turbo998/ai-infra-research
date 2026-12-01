import unittest
from experiments.enterprise_lxp_roleplay_coaching_skill_certification_sizer.run import run_model


class TestEnterpriseLxpRoleplayCoachingSizer(unittest.TestCase):
    def test_lxp_roleplay_metrics(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 733)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["voice_roleplay_m2e_ms"], 320.0)
        self.assertEqual(hybrid["compliance_sop_drift_pct"], 0.0)
        self.assertEqual(res["lxp_metrics"]["three_year_savings_pct"], 85.4)


if __name__ == "__main__":
    unittest.main()
