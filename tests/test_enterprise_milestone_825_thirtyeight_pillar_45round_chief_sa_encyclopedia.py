import unittest
from experiments.enterprise_milestone_825_thirtyeight_pillar_45round_chief_sa_encyclopedia.run import (
    evaluate_milestone_825_encyclopedia,
)


class TestEnterpriseMilestone825Encyclopedia(unittest.TestCase):
    def test_milestone_825_rollup(self) -> None:
        res = evaluate_milestone_825_encyclopedia()
        self.assertEqual(res["guide_id"], 825)
        gt = res["grand_total_38_pillars"]
        self.assertEqual(gt["total_pillars"], 38)
        self.assertEqual(gt["total_bilingual_guides"], 827)
        self.assertEqual(gt["total_h5_labs"], 440)
        self.assertEqual(gt["baseline_total_gpus"], 3672)
        self.assertEqual(gt["optimized_total_gpus"], 1110)
        self.assertAlmostEqual(gt["net_3yr_savings_usd_m"], 197.18, places=2)


if __name__ == "__main__":
    unittest.main()
