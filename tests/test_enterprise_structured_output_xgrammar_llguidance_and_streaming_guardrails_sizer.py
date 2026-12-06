import unittest
from experiments.enterprise_structured_output_xgrammar_llguidance_and_streaming_guardrails_sizer.run import (
    evaluate_structured_output_and_guardrails_sizer,
)


class TestStructuredOutputAndGuardrailsSizer(unittest.TestCase):
    def test_xgrammar_and_speculative_guardrails(self) -> None:
        res = evaluate_structured_output_and_guardrails_sizer()
        self.assertEqual(res["Guide_ID"], "#803")
        opt_d = res["Architecture_Comparison"][
            "OptionD_XGrammar_38us_Plus_Parallel_Speculative_MIG_Guardrail"
        ]
        self.assertEqual(opt_d["CPU_Mask_Compute_us"], 38.0)
        self.assertEqual(opt_d["Added_Guardrail_TTFT_ms"], 0.0)
        self.assertEqual(opt_d["Total_H200_GPUs"], 46)
        self.assertEqual(opt_d["TCO_Reduction_Pct"], 42.5)


if __name__ == "__main__":
    unittest.main()
