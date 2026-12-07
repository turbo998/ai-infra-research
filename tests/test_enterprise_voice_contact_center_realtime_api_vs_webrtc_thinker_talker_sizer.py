import unittest
from experiments.enterprise_voice_contact_center_realtime_api_vs_webrtc_thinker_talker_sizer.run import (
    evaluate_voice_contact_center_sizer,
)


class TestEnterpriseVoiceContactCenterSizer(unittest.TestCase):
    def test_voice_contact_center_metrics(self) -> None:
        res = evaluate_voice_contact_center_sizer()
        self.assertEqual(res["guide_id"], 856)
        base = res["baseline_serial_cascade_and_cloud_api"]
        tgt = res["target_webrtc_thinker_talker_pd"]
        self.assertEqual(base["unoptimized_self_hosted_h200_gpus"], 90)
        self.assertEqual(tgt["total_gpus"], 24)
        self.assertEqual(tgt["voice_to_voice_p99_ms"], 270.0)
        self.assertAlmostEqual(tgt["three_year_tco_savings_vs_unoptimized_gpu_usd_m"], 4.94, places=2)


if __name__ == "__main__":
    unittest.main()
