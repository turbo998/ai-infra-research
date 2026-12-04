import unittest
from experiments.enterprise_milestone_765_complete_767guide_20round_master_bible.run import run_model


class TestEnterpriseMilestone765MasterBible(unittest.TestCase):
    def test_milestone_765_bible(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 765)
        best = res["modes"][-1]
        self.assertEqual(best["l40s_gpus"], 34)
        self.assertEqual(best["h200_gpus"], 192)
        self.assertEqual(best["sla_goodput_pct"], 99.7)
        self.assertEqual(res["milestone_metrics"]["total_bilingual_guides"], 767)
        self.assertEqual(res["milestone_metrics"]["total_interactive_h5_labs"], 380)
        self.assertEqual(res["milestone_metrics"]["h200_reduction_vs_silos_pct"], 81.2)
        self.assertEqual(res["milestone_metrics"]["three_year_savings_vs_cloud_usd"], 67_065_200)


if __name__ == "__main__":
    unittest.main()
