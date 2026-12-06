import unittest
from experiments.enterprise_confidential_ai_gpu_tee_h200_blackwell_tdx_attestation_sizer.run import (
    evaluate_confidential_ai_gpu_tee_sizer,
)


class TestConfidentialAiGpuTeeSizer(unittest.TestCase):
    def test_tee_overhead_and_savings(self) -> None:
        res = evaluate_confidential_ai_gpu_tee_sizer()
        self.assertEqual(res["Guide_ID"], "#808")
        ppcie = res["TEE_Comparison"]["OptionC_Tuned_Hopper_H200_PPCIE_PinnedRings"]
        b200 = res["TEE_Comparison"]["OptionD_Blackwell_B200_Native_LineRate_TEE_IO"]
        self.assertEqual(ppcie["TEE_Latency_Tax_Pct"], 8.6)
        self.assertEqual(ppcie["Savings_vs_Naive_CC_USD_M"], 1.89)
        self.assertEqual(b200["TEE_Latency_Tax_Pct"], 2.4)
        self.assertEqual(b200["Savings_vs_Naive_CC_Pct"], 63.8)


if __name__ == "__main__":
    unittest.main()
