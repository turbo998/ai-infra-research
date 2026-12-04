import unittest
from experiments.enterprise_realtime_voice_thinker_talker_codec_pd_sizer.run import run_model


class TestEnterpriseRealtimeVoiceThinkerTalker757(unittest.TestCase):
    def test_voice_thinker_talker_757(self) -> None:
        res = run_model()
        self.assertEqual(res["guide_number"], 757)
        best = res["options"][-1]
        self.assertEqual(best["l40s_gpus"], 4)
        self.assertEqual(best["h200_gpus"], 20)
        self.assertEqual(best["p99_v2v_ms"], 275.0)
        self.assertEqual(res["summary"]["three_year_savings_vs_cloud_api_pct"], 82.9)


if __name__ == "__main__":
    unittest.main()
