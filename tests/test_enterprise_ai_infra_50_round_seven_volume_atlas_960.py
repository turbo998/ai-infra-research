import unittest
from experiments.enterprise_ai_infra_50_round_seven_volume_atlas_960.run import evaluate_50_round_seven_volume_atlas_960


class TestEnterpriseAiInfra50RoundSevenVolumeAtlas960(unittest.TestCase):
    def test_50_round_seven_volume_rollup(self) -> None:
        res = evaluate_50_round_seven_volume_atlas_960()
        self.assertEqual(res["guide_id"], 960)
        self.assertEqual(res["h5_id"], 575)
        tot = res["seven_volume_grand_total"]
        self.assertEqual(tot["baseline_gpus"], 4708)
        self.assertEqual(tot["optimized_gpus"], 2138)
        self.assertAlmostEqual(tot["cumulative_3yr_savings_usd_m"], 188.90, places=2)


if __name__ == "__main__":
    unittest.main()
