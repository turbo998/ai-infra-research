import unittest
from experiments.enterprise_milestone_745_four_pillar_sa_master_sizing_workbench.run import run_model


class TestEnterpriseMilestone745FourPillarWorkbench(unittest.TestCase):
    def test_milestone_745_metrics(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 745)
        best = res["platforms"][-1]
        self.assertEqual(best["h200_gpus"], 56)
        self.assertEqual(best["sla_goodput_pct"], 99.6)
        self.assertEqual(res["milestone_metrics"]["total_bilingual_guides"], 747)
        self.assertEqual(res["milestone_metrics"]["total_interactive_h5_labs"], 360)
        self.assertEqual(res["milestone_metrics"]["three_year_savings_pct"], 78.6)


if __name__ == "__main__":
    unittest.main()
