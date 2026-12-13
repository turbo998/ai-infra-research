import unittest
from experiments.enterprise_ai_storage_3fs_lustre_weka_gds_checkpoint_952.run import evaluate_ai_storage_checkpoint_952


class TestEnterpriseAiStorageCheckpoint952(unittest.TestCase):
    def test_two_phase_checkpoint_and_storage_metrics(self) -> None:
        res = evaluate_ai_storage_checkpoint_952()
        self.assertEqual(res["guide_id"], 952)
        self.assertEqual(res["h5_id"], 567)
        target = res["target_two_phase_async_storage"]
        self.assertAlmostEqual(target["two_phase_stall_sec"], 3.1, places=1)
        self.assertEqual(target["reclaimed_h200_gpus"], 48)
        self.assertAlmostEqual(target["reclaimed_compute_usd_m"], 3.46, places=2)


if __name__ == "__main__":
    unittest.main()
