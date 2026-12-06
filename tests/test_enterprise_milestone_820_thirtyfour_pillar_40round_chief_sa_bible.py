import unittest
from experiments.enterprise_milestone_820_thirtyfour_pillar_40round_chief_sa_bible.run import (
    evaluate_milestone_820_bible,
)


class TestEnterpriseMilestone820Bible(unittest.TestCase):
    def test_milestone_820_rollup(self) -> None:
        res = evaluate_milestone_820_bible()
        self.assertEqual(res["guide_id"], 820)
        gt = res["grand_total_34_pillars"]
        self.assertEqual(gt["total_pillars"], 34)
        self.assertEqual(gt["total_bilingual_guides"], 822)
        self.assertEqual(gt["total_h5_labs"], 435)
        self.assertEqual(gt["baseline_total_gpus"], 3304)
        self.assertEqual(gt["optimized_total_gpus"], 1034)
        self.assertAlmostEqual(gt["net_3yr_savings_usd_m"], 172.56, places=2)


if __name__ == "__main__":
    unittest.main()
