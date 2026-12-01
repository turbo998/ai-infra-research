import unittest
from experiments.enterprise_milestone_715_cybersecurity_soc_siem_triage_soar_sizer.run import run_model


class TestEnterpriseMilestone715CybersecuritySocSizer(unittest.TestCase):
    def test_soc_funnel_and_mttr(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 715)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["log_prompt_injection_bypass_pct"], 0.0)
        self.assertEqual(hybrid["mitre_attack_chain_f1_pct"], 96.2)
        self.assertEqual(res["soc_funnel"]["mttr_reduction_pct"], 94.1)
        self.assertEqual(res["soc_funnel"]["three_year_savings_pct"], 76.9)


if __name__ == "__main__":
    unittest.main()
