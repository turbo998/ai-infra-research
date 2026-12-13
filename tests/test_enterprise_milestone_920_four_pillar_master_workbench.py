import unittest
from experiments.enterprise_milestone_920_four_pillar_master_workbench.run import evaluate_milestone_920_four_pillar_atlas


class TestEnterpriseMilestone920FourPillarAtlas(unittest.TestCase):
    def test_milestone_920_totals(self) -> None:
        res = evaluate_milestone_920_four_pillar_atlas()
        self.assertEqual(res["guide_id"], 920)
        self.assertEqual(res["h5_id"], 535)
        self.assertEqual(res["repository_totals"]["total_bilingual_guides"], 922)
        self.assertEqual(res["repository_totals"]["interactive_h5_pages"], 535)
        self.assertAlmostEqual(res["summary_metrics"]["total_three_year_savings_usd_m"], 40.13, places=2)


if __name__ == "__main__":
    unittest.main()
