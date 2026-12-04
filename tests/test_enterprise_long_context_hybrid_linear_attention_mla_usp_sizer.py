import unittest
from experiments.enterprise_long_context_hybrid_linear_attention_mla_usp_sizer.run import run_model


class TestEnterpriseLongContextHybridAttentionUSPSizer756(unittest.TestCase):
    def test_long_context_hybrid_usp_756(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 756)
        best = res["options"][-1]
        self.assertEqual(best["h200_gpus"], 24)
        self.assertEqual(best["kv_gib_at_256k"], 5.04)
        self.assertEqual(res["summary"]["kv_reduction_hybrid_vs_gqa_pct"], 87.4)
        self.assertEqual(res["summary"]["gpu_reduction_vs_gqa_tp8_pct"], 75.0)


if __name__ == "__main__":
    unittest.main()
