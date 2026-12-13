import unittest
from experiments.enterprise_ai_infra_60_round_nine_volume_atlas_970.run import evaluate_60_round_nine_volume_atlas_970


class TestEnterpriseAiInfra60RoundNineVolumeAtlas970(unittest.TestCase):
    def test_60_round_nine_volume_rollup(self) -> None:
        res = evaluate_60_round_nine_volume_atlas_970()
        self.assertEqual(res["guide_id"], 970)
        self.assertEqual(res["h5_id"], 585)
        tot = res["nine_volume_grand_total"]
        self.assertEqual(tot["baseline_gpus"], 4964)
        self.assertEqual(tot["optimized_gpus"], 2188)
        self.assertAlmostEqual(tot["cumulative_3yr_savings_usd_m"], 205.84, places=2)


if __name__ == "__main__":
    unittest.main()
