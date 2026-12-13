import unittest
from experiments.enterprise_llm_evals_redteaming_judge_sizer_969.run import evaluate_llm_evals_redteaming_969


class TestEnterpriseLlmEvalsRedteaming969(unittest.TestCase):
    def test_2tier_eval_funnel_and_judge_savings(self) -> None:
        res = evaluate_llm_evals_redteaming_969()
        self.assertEqual(res["guide_id"], 969)
        self.assertEqual(res["h5_id"], 584)
        target = res["target_2tier_funnel_14b_judge"]
        self.assertAlmostEqual(target["spearman_r_with_humans"], 0.94, places=2)
        self.assertEqual(target["pr_gate_minutes"], 14)
        self.assertAlmostEqual(target["savings_usd_m"], 1.70, places=2)


if __name__ == "__main__":
    unittest.main()
