import unittest
from experiments.enterprise_milestone_755_end_to_end_sa_scenario_architecture_atlas.run import run_model


class TestEnterpriseMilestone755ScenarioAtlas(unittest.TestCase):
    def test_milestone_755_atlas(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 755)
        best = res["modes"][-1]
        self.assertEqual(best["h200_gpus"], 96)
        self.assertEqual(best["sla_goodput_pct"], 99.6)
        self.assertEqual(res["milestone_metrics"]["total_bilingual_guides"], 757)
        self.assertEqual(res["milestone_metrics"]["total_interactive_h5_labs"], 370)
        self.assertEqual(res["milestone_metrics"]["h200_reduction_vs_silos_pct"], 79.3)
        self.assertEqual(res["milestone_metrics"]["three_year_savings_vs_silos_usd"], 29_968_704)


if __name__ == "__main__":
    unittest.main()
