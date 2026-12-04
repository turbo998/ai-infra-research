import unittest
from experiments.enterprise_milestone_760_complete_762guide_15round_master_encyclopedia.run import run_model


class TestEnterpriseMilestone760MasterEncyclopedia(unittest.TestCase):
    def test_milestone_760_encyclopedia(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 760)
        best = res["modes"][-1]
        self.assertEqual(best["l40s_gpus"], 24)
        self.assertEqual(best["h200_gpus"], 144)
        self.assertEqual(best["sla_goodput_pct"], 99.6)
        self.assertEqual(res["milestone_metrics"]["total_bilingual_guides"], 762)
        self.assertEqual(res["milestone_metrics"]["total_interactive_h5_labs"], 375)
        self.assertEqual(res["milestone_metrics"]["h200_reduction_vs_silos_pct"], 81.1)
        self.assertEqual(res["milestone_metrics"]["three_year_savings_vs_silos_usd"], 48_652_352)


if __name__ == "__main__":
    unittest.main()
