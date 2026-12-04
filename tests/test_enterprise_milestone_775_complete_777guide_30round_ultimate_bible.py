import unittest
from experiments.enterprise_milestone_775_complete_777guide_30round_ultimate_bible.run import run_model


class TestEnterpriseMilestone775UltimateBible(unittest.TestCase):
    def test_milestone_775_totals_and_consolidation(self) -> None:
        res = run_model()
        self.assertEqual(res["repository_milestone"]["total_bilingual_guides"], 777)
        self.assertEqual(res["repository_milestone"]["total_h5_labs"], 390)
        self.assertEqual(res["enterprise_ai_factory"]["silo_h200_gpus"], 1840)
        self.assertEqual(res["enterprise_ai_factory"]["unified_l40s_gpus"], 48)
        self.assertEqual(res["enterprise_ai_factory"]["unified_h200_gpus"], 312)
        self.assertAlmostEqual(res["enterprise_ai_factory"]["h200_reduction_pct"], 83.0, places=1)
        self.assertAlmostEqual(res["enterprise_ai_factory"]["sla_availability_pct"], 99.992, places=3)
        self.assertGreater(res["tco_3yr"]["savings_vs_cloud_usd"], 130_000_000)


if __name__ == "__main__":
    unittest.main()
