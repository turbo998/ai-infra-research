import unittest
from experiments.enterprise_milestone_940_thirty_round_triple_volume_atlas.run import evaluate_milestone_940_triple_volume_atlas


class TestEnterpriseMilestone940TripleVolumeAtlas(unittest.TestCase):
    def test_milestone_940_totals(self) -> None:
        res = evaluate_milestone_940_triple_volume_atlas()
        self.assertEqual(res["guide_id"], 940)
        self.assertEqual(res["h5_id"], 555)
        self.assertEqual(res["repository_totals"]["total_bilingual_guides"], 942)
        self.assertEqual(res["repository_totals"]["interactive_h5_labs"], 555)
        gt = res["grand_total"]
        self.assertEqual(gt["baseline_gpus"] - gt["optimized_gpus"], gt["reclaimed_gpus"])
        self.assertAlmostEqual(gt["total_3yr_savings_usd_m"], 116.44, places=2)


if __name__ == "__main__":
    unittest.main()
