import unittest
from experiments.enterprise_blue_green_sleep_mode_shadow_rollout_972.run import evaluate_blue_green_sleep_mode_972


class TestEnterpriseBlueGreenSleepMode972(unittest.TestCase):
    def test_sleep_mode_flip_and_blue_green_savings(self) -> None:
        res = evaluate_blue_green_sleep_mode_972()
        self.assertEqual(res["guide_id"], 972)
        self.assertEqual(res["h5_id"], 587)
        target = res["target_ddr5_sleep_mode_canary"]
        self.assertAlmostEqual(target["weight_flip_or_rollback_s"], 0.6, places=1)
        self.assertEqual(target["optimized_h200_gpus"], 36)
        self.assertAlmostEqual(target["savings_usd_m"], 2.02, places=2)


if __name__ == "__main__":
    unittest.main()
