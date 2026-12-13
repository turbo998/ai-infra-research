import unittest
from experiments.enterprise_gpu_capacity_three_watermarks_vram_bandwidth_roofline_914.run import evaluate_gpu_three_watermarks_914


class TestEnterpriseGpuThreeWatermarks914(unittest.TestCase):
    def test_three_watermarks_metrics(self) -> None:
        res = evaluate_gpu_three_watermarks_914()
        self.assertEqual(res["guide_id"], 914)
        self.assertEqual(res["h5_id"], 529)
        target = res["target_three_watermark_fp8_sizing"]
        self.assertEqual(target["final_max_watermark_gpus"], 28)
        self.assertEqual(target["achieved_tpot_ms"], 9.4)
        self.assertAlmostEqual(target["three_year_savings_usd_m"], 4.32, places=2)


if __name__ == "__main__":
    unittest.main()
