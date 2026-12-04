import unittest
from experiments.enterprise_batch_offline_inference_cloud_batch_api_spot_tidal_sizer.run import run_model


class TestEnterpriseBatchOfflineInferenceSizer(unittest.TestCase):
    def test_batch_throughput_and_tidal_sizing(self) -> None:
        res = run_model()
        self.assertAlmostEqual(res["throughput_and_caching"]["throughput_multiplier_x"], 3.40, places=2)
        self.assertEqual(res["fleet_and_tco"]["online_mode_h200_gpus"], 112)
        self.assertEqual(res["fleet_and_tco"]["dedicated_batch_h200_gpus"], 16)
        self.assertAlmostEqual(res["fleet_and_tco"]["dedicated_gpu_reduction_pct"], 85.7, places=1)
        self.assertEqual(res["fleet_and_tco"]["savings_vs_cloud_usd"], 13_320_000.0)


if __name__ == "__main__":
    unittest.main()
