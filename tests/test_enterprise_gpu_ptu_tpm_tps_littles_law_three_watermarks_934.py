import unittest
from experiments.enterprise_gpu_ptu_tpm_tps_littles_law_three_watermarks_934.run import evaluate_three_watermark_gpu_ptu_934


class TestEnterpriseThreeWatermarkGpuPtu934(unittest.TestCase):
    def test_three_watermarks_and_ptu_conversion(self) -> None:
        res = evaluate_three_watermark_gpu_ptu_934()
        self.assertEqual(res["guide_id"], 934)
        self.assertEqual(res["h5_id"], 549)
        target = res["target_three_watermark_sizer"]
        self.assertEqual(
            max(target["n_vram_gpus"], target["n_bw_tp_min_gpus"], target["n_compute_gpus"]),
            target["final_h200_gpus"],
        )
        self.assertEqual(target["final_h200_gpus"], 32)
        self.assertEqual(target["optimized_cloud_ptus"], 292)
        self.assertAlmostEqual(target["savings_usd_m"], 4.03, places=2)


if __name__ == "__main__":
    unittest.main()
