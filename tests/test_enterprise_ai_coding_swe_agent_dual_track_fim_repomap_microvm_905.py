import unittest
from experiments.enterprise_ai_coding_swe_agent_dual_track_fim_repomap_microvm_905.run import evaluate_ai_coding_swe_905


class TestEnterpriseAiCodingSwe905(unittest.TestCase):
    def test_dual_track_fim_and_swe_agent(self) -> None:
        res = evaluate_ai_coding_swe_905()
        self.assertEqual(res["guide_id"], 905)
        self.assertEqual(res["h5_id"], 520)
        target = res["target_88_12_dual_track"]
        self.assertEqual(target["fim_p95_ttft_ms"], 68.0)
        self.assertEqual(target["total_gpus"], 24)
        self.assertAlmostEqual(target["savings_vs_saas_usd_m"], 5.42, places=2)


if __name__ == "__main__":
    unittest.main()
