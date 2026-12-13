import unittest
from experiments.enterprise_ai_infra_45_round_six_volume_atlas_955.run import evaluate_45_round_six_volume_atlas_955


class TestEnterpriseAiInfra45RoundSixVolumeAtlas955(unittest.TestCase):
    def test_45_round_six_volume_rollup(self) -> None:
        res = evaluate_45_round_six_volume_atlas_955()
        self.assertEqual(res["guide_id"], 955)
        self.assertEqual(res["h5_id"], 570)
        tot = res["six_volume_grand_total"]
        self.assertEqual(tot["baseline_gpus"], 3956)
        self.assertEqual(tot["optimized_gpus"], 1626)
        self.assertAlmostEqual(tot["cumulative_3yr_savings_usd_m"], 170.88, places=2)


if __name__ == "__main__":
    unittest.main()
