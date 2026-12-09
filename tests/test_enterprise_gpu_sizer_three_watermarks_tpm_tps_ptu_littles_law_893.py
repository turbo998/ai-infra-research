import unittest
from experiments.enterprise_gpu_sizer_three_watermarks_tpm_tps_ptu_littles_law_893.run import evaluate_gpu_sizer_893


class TestEnterpriseGpuSizer893(unittest.TestCase):
    def test_three_watermarks_and_ptu(self) -> None:
        res = evaluate_gpu_sizer_893()
        self.assertEqual(res["guide_id"], 893)
        self.assertEqual(res["h5_id"], 508)
        target = res["target_three_watermark_sizer"]
        self.assertEqual(target["fleet_h200_gpus"], 40)
        self.assertEqual(target["cloud_ptus"], 333)
        self.assertEqual(target["littles_law_b_active"], 2936)


if __name__ == "__main__":
    unittest.main()
