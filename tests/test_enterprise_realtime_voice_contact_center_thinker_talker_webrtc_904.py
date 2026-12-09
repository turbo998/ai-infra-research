import unittest
from experiments.enterprise_realtime_voice_contact_center_thinker_talker_webrtc_904.run import evaluate_realtime_voice_904


class TestEnterpriseRealtimeVoice904(unittest.TestCase):
    def test_thinker_talker_voice_metrics(self) -> None:
        res = evaluate_realtime_voice_904()
        self.assertEqual(res["guide_id"], 904)
        self.assertEqual(res["h5_id"], 519)
        target = res["target_webrtc_thinker_talker"]
        self.assertLessEqual(target["p99_m2e_ms"], 280.0)
        self.assertEqual(target["total_gpus"], 24)
        self.assertAlmostEqual(target["savings_vs_monolithic_usd_m"], 5.37, places=2)


if __name__ == "__main__":
    unittest.main()
