import unittest
from experiments.enterprise_data_curation_dedup_lora_dpo_grpo_posttraining_sizer.run import run_model


class TestEnterpriseDataCurationPostTrainingSizer(unittest.TestCase):
    def test_dedup_and_grpo_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["data_curation"]["dedup_speedup_x"], 28.3, places=1)
        self.assertEqual(res["memory_and_compute_70b"]["full_sft_static_vram_gb"], 1120)
        self.assertAlmostEqual(res["memory_and_compute_70b"]["sft_compute_reduction_pct"], 94.3, places=1)
        self.assertAlmostEqual(res["memory_and_compute_70b"]["grpo_speedup_x"], 2.85, places=2)
        self.assertEqual(res["quality_and_tco"]["tidal_dedicated_h200_gpus"], 0)
        self.assertEqual(res["quality_and_tco"]["net_3yr_savings_usd"], 3_540_000.0)


if __name__ == "__main__":
    unittest.main()
