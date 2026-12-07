import unittest
from experiments.enterprise_gpu_capacity_sizer_three_watermarks_tpm_tps_ptu_littles_law.run import (
    evaluate_three_watermark_gpu_sizer,
)


class TestEnterpriseThreeWatermarkGpuSizer(unittest.TestCase):
    def test_three_watermark_gpu_sizer_metrics(self) -> None:
        res = evaluate_three_watermark_gpu_sizer()
        self.assertEqual(res["guide_id"], 836)
        base = res["baseline_naive_padded_sizing"]
        tgt = res["target_three_watermark_littles_law"]
        self.assertEqual(base["total_h200_gpus"], 96)
        self.assertEqual(tgt["total_h200_gpus"], 40)
        self.assertEqual(
            tgt["total_h200_gpus"],
            max(
                tgt["watermark_1_memory_h200_gpus"],
                tgt["watermark_2_bandwidth_h200_gpus"],
                tgt["watermark_3_prefill_compute_h200_gpus"],
            ),
        )
        self.assertAlmostEqual(tgt["three_year_tco_savings_usd_m"], 4.03, places=2)


if __name__ == "__main__":
    unittest.main()
