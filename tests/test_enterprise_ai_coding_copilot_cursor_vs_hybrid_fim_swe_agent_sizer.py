import unittest
from experiments.enterprise_ai_coding_copilot_cursor_vs_hybrid_fim_swe_agent_sizer.run import (
    evaluate_ai_coding_platform_sizer,
)


class TestEnterpriseAiCodingPlatformSizer(unittest.TestCase):
    def test_ai_coding_platform_metrics(self) -> None:
        res = evaluate_ai_coding_platform_sizer()
        self.assertEqual(res["guide_id"], 857)
        base = res["baseline_monolithic_and_pure_saas"]
        tgt = res["target_hybrid_dual_track_fim_swe"]
        self.assertEqual(base["monolithic_h200_gpus"], 88)
        self.assertEqual(tgt["total_gpus"], 24)
        self.assertEqual(tgt["fim_p99_ttft_ms"], 68.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_vs_monolithic_gpu_usd_m"], 5.00, places=2)


if __name__ == "__main__":
    unittest.main()
