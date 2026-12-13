import unittest
from experiments.enterprise_realtime_voice_agent_webrtc_ttfa_957.run import evaluate_realtime_voice_agent_957


class TestEnterpriseRealtimeVoiceAgent957(unittest.TestCase):
    def test_voice_ttfa_and_tco_savings(self) -> None:
        res = evaluate_realtime_voice_agent_957()
        self.assertEqual(res["guide_id"], 957)
        self.assertEqual(res["h5_id"], 572)
        target = res["target_webrtc_streaming_cascade"]
        self.assertEqual(target["ttfa_breakdown_ms"]["total_p95_ttfa_ms"], 245)
        self.assertAlmostEqual(target["savings_vs_saas_usd_m"], 5.28, places=2)


if __name__ == "__main__":
    unittest.main()
