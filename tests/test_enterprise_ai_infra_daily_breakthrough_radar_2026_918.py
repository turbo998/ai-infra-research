import unittest
from experiments.enterprise_ai_infra_daily_breakthrough_radar_2026_918.run import evaluate_ai_infra_breakthrough_radar_918


class TestEnterpriseAiInfraBreakthroughRadar918(unittest.TestCase):
    def test_breakthrough_radar_metrics(self) -> None:
        res = evaluate_ai_infra_breakthrough_radar_918()
        self.assertEqual(res["guide_id"], 918)
        self.assertEqual(res["h5_id"], 533)
        self.assertEqual(res["portfolio_upgrade_impact"]["upgraded_2026_stack_gpus"], 36)
        self.assertAlmostEqual(res["portfolio_upgrade_impact"]["three_year_savings_usd_m"], 6.63, places=2)


if __name__ == "__main__":
    unittest.main()
