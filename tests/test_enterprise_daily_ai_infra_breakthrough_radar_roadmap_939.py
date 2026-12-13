import unittest
from experiments.enterprise_daily_ai_infra_breakthrough_radar_roadmap_939.run import evaluate_breakthrough_radar_roadmap_939


class TestEnterpriseBreakthroughRadarRoadmap939(unittest.TestCase):
    def test_two_phase_breakthrough_roadmap(self) -> None:
        res = evaluate_breakthrough_radar_roadmap_939()
        self.assertEqual(res["guide_id"], 939)
        self.assertEqual(res["h5_id"], 554)
        self.assertEqual(res["phase1_zero_capex_software"]["remaining_h200_gpus"], 56)
        self.assertEqual(res["phase2_full_codesign_stack"]["final_gpus"], 36)
        self.assertAlmostEqual(res["phase2_full_codesign_stack"]["cumulative_savings_usd_m"], 6.63, places=2)


if __name__ == "__main__":
    unittest.main()
