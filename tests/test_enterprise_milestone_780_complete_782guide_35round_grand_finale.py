import unittest
from experiments.enterprise_milestone_780_complete_782guide_35round_grand_finale.run import run_model


class TestEnterpriseMilestone780GrandFinale(unittest.TestCase):
    def test_milestone_780_totals_and_consolidation(self) -> None:
        res = run_model()
        self.assertEqual(res["repository_milestone"]["total_bilingual_guides"], 782)
        self.assertEqual(res["repository_milestone"]["total_h5_labs"], 395)
        self.assertEqual(res["enterprise_ai_factory"]["silo_h200_gpus"], 2120)
        self.assertEqual(res["enterprise_ai_factory"]["unified_l40s_gpus"], 60)
        self.assertEqual(res["enterprise_ai_factory"]["unified_h200_gpus"], 368)
        self.assertAlmostEqual(res["enterprise_ai_factory"]["h200_reduction_pct"], 82.6, places=1)
        self.assertEqual(res["tco_3yr"]["savings_vs_cloud_usd"], 161_530_000.0)


if __name__ == "__main__":
    unittest.main()
