import unittest
from experiments.enterprise_milestone_730_h200_b300_mi355x_rubin_generational_tco_sizer.run import run_model


class TestEnterpriseMilestone730GenerationalGpuSizer(unittest.TestCase):
    def test_generational_token_cost_reduction(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 730)
        m = res["milestone_metrics"]
        self.assertEqual(m["total_bilingual_guides_in_repo"], 732)
        self.assertEqual(m["hybrid_b300_cost_per_1m_usd"], 0.014)
        self.assertEqual(m["token_cost_reduction_factor_x"], 3.0)


if __name__ == "__main__":
    unittest.main()
