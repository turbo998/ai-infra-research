import unittest
from experiments.enterprise_milestone_750_complete_752guide_sa_master_bible.run import run_model


class TestEnterpriseMilestone750MasterBible(unittest.TestCase):
    def test_milestone_750_metrics(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 750)
        best = res["stages"][-1]
        self.assertEqual(best["h200_gpus"], 64)
        self.assertEqual(best["sla_goodput_pct"], 99.7)
        self.assertEqual(res["milestone_metrics"]["total_bilingual_guides"], 752)
        self.assertEqual(res["milestone_metrics"]["total_interactive_h5_labs"], 365)
        self.assertEqual(res["milestone_metrics"]["three_year_savings_usd"], 22_846_000)
        self.assertEqual(res["milestone_metrics"]["three_year_savings_pct"], 79.4)


if __name__ == "__main__":
    unittest.main()
