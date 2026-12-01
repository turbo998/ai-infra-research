import unittest
from experiments.enterprise_milestone_728_twenty_scenario_gpu_consolidation_factory_atlas.run import run_model


class TestEnterpriseMilestone728TwentyScenarioAtlas(unittest.TestCase):
    def test_twenty_scenario_consolidation(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 728)
        s = res["summary"]
        self.assertEqual(s["total_bilingual_guides_in_repo"], 730)
        self.assertEqual(s["consolidated_factory_gpus"], 148)
        self.assertEqual(s["gpu_consolidation_reduction_pct"], 76.9)
        self.assertEqual(s["net_3yr_savings_m_usd"], 162.82)
        self.assertEqual(s["net_3yr_savings_pct"], 81.1)


if __name__ == "__main__":
    unittest.main()
