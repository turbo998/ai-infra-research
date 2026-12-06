import unittest
from experiments.enterprise_milestone_835_fortysix_pillar_55round_450h5_grand_finale_bible.run import (
    evaluate_milestone_835_grand_finale,
)


class TestEnterpriseMilestone835GrandFinale(unittest.TestCase):
    def test_milestone_835_rollup(self) -> None:
        res = evaluate_milestone_835_grand_finale()
        self.assertEqual(res["guide_id"], 835)
        gt = res["grand_total_46_pillars"]
        self.assertEqual(gt["total_pillars"], 46)
        self.assertEqual(gt["total_rounds_in_shift"], 55)
        self.assertEqual(gt["total_bilingual_guides"], 837)
        self.assertEqual(gt["total_h5_labs"], 450)
        self.assertEqual(gt["baseline_total_gpus"], 4360)
        self.assertEqual(gt["optimized_total_gpus"], 1304)
        self.assertAlmostEqual(gt["net_3yr_savings_usd_m"], 236.47, places=2)


if __name__ == "__main__":
    unittest.main()
