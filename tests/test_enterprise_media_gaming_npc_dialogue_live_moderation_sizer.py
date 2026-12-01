import unittest
from experiments.enterprise_media_gaming_npc_dialogue_live_moderation_sizer.run import run_model


class TestEnterpriseMediaGamingNpcModerationSizer(unittest.TestCase):
    def test_media_gaming_metrics(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 732)
        hybrid = res["platforms"][-1]
        self.assertEqual(hybrid["npc_dialogue_ttft_p99_ms"], 162.0)
        self.assertEqual(hybrid["lore_canon_violation_pct"], 0.0)
        self.assertEqual(res["media_metrics"]["three_year_savings_pct"], 78.5)


if __name__ == "__main__":
    unittest.main()
