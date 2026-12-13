import unittest
from experiments.enterprise_ai_infra_55_round_eight_volume_atlas_965.run import evaluate_55_round_eight_volume_atlas_965


class TestEnterpriseAiInfra55RoundEightVolumeAtlas965(unittest.TestCase):
    def test_55_round_eight_volume_rollup(self) -> None:
        res = evaluate_55_round_eight_volume_atlas_965()
        self.assertEqual(res["guide_id"], 965)
        self.assertEqual(res["h5_id"], 580)
        tot = res["eight_volume_grand_total"]
        self.assertEqual(tot["baseline_gpus"], 4844)
        self.assertEqual(tot["optimized_gpus"], 2156)
        self.assertAlmostEqual(tot["cumulative_3yr_savings_usd_m"], 197.39, places=2)


if __name__ == "__main__":
    unittest.main()
