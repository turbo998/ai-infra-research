import unittest
from experiments.enterprise_ai_infra_65_round_ten_volume_atlas_975.run import evaluate_65_round_ten_volume_atlas_975


class TestEnterpriseAiInfra65RoundTenVolumeAtlas975(unittest.TestCase):
    def test_65_round_ten_volume_rollup(self) -> None:
        res = evaluate_65_round_ten_volume_atlas_975()
        self.assertEqual(res["guide_id"], 975)
        self.assertEqual(res["h5_id"], 590)
        tot = res["ten_volume_grand_total"]
        self.assertEqual(tot["baseline_gpus"], 5148)
        self.assertEqual(tot["optimized_gpus"], 2272)
        self.assertAlmostEqual(tot["cumulative_3yr_savings_usd_m"], 213.31, places=2)


if __name__ == "__main__":
    unittest.main()
