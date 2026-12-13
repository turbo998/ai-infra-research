import unittest
from experiments.enterprise_reasoning_llm_cot_budget_tiered_routing_mtp_919.run import evaluate_reasoning_llm_cot_sizer_919


class TestEnterpriseReasoningLlmCotSizer919(unittest.TestCase):
    def test_reasoning_cot_metrics(self) -> None:
        res = evaluate_reasoning_llm_cot_sizer_919()
        self.assertEqual(res["guide_id"], 919)
        self.assertEqual(res["h5_id"], 534)
        target = res["target_tiered_cot_mtp"]
        self.assertEqual(target["weighted_avg_output_tokens"], 635)
        self.assertEqual(target["empty_answer_rate_pct"], 0.0)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 7.20, places=2)


if __name__ == "__main__":
    unittest.main()
