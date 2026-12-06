import unittest
from experiments.enterprise_realtime_voice_agent_asr_llm_tts_vs_native_s2s_latency_sizer.run import (
    evaluate_realtime_voice_agent_sizer,
)


class TestRealtimeVoiceAgentSizer(unittest.TestCase):
    def test_voice_agent_v2v_and_tco(self) -> None:
        res = evaluate_realtime_voice_agent_sizer()
        self.assertEqual(res["Guide_ID"], "#807")
        opt_d = res["Architecture_Comparison"][
            "OptionD_Streaming_Clause_Pipelined_Hybrid_Plus_MIG"
        ]
        self.assertEqual(opt_d["P99_V2V_ms"], 280.0)
        self.assertEqual(opt_d["Tool_Call_Accuracy_Pct"], 99.4)
        self.assertEqual(opt_d["Fleet_H200_GPUs"], 16)
        self.assertEqual(opt_d["Savings_vs_Native_S2S_USD_M"], 4.41)


if __name__ == "__main__":
    unittest.main()
