import unittest
from experiments.enterprise_ai_coding_fim_swe_agent_repomap_microvm_sizer.run import run_model


class TestEnterpriseAICodingFIMSWESizer758(unittest.TestCase):
    def test_ai_coding_fim_swe_758(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 758)
        best = res["options"][-1]
        self.assertEqual(best["l40s_gpus"], 8)
        self.assertEqual(best["h200_gpus"], 16)
        self.assertEqual(best["monthly_cost_per_dev_usd"], 9.20)
        self.assertEqual(res["summary"]["three_year_savings_vs_saas_pct"], 76.4)


if __name__ == "__main__":
    unittest.main()
