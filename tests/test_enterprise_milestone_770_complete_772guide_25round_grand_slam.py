import unittest
from experiments.enterprise_milestone_770_complete_772guide_25round_grand_slam.run import run_model


class TestEnterpriseMilestone770GrandSlam(unittest.TestCase):
    def test_milestone_770_totals_and_consolidation(self) -> None:
        res = run_model()
        self.assertEqual(res["repository_milestone"]["total_bilingual_guides"], 772)
        self.assertEqual(res["repository_milestone"]["total_h5_labs"], 385)
        self.assertEqual(res["enterprise_ai_factory"]["silo_h200_gpus"], 1320)
        self.assertEqual(res["enterprise_ai_factory"]["unified_l40s_gpus"], 44)
        self.assertEqual(res["enterprise_ai_factory"]["unified_h200_gpus"], 232)
        self.assertAlmostEqual(res["enterprise_ai_factory"]["h200_reduction_pct"], 82.4, places=1)
        self.assertGreater(res["tco_3yr"]["savings_vs_cloud_usd"], 90_000_000)


if __name__ == "__main__":
    unittest.main()
