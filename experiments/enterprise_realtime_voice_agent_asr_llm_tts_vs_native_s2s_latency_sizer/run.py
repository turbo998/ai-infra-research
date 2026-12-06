from __future__ import annotations

import json
from pathlib import Path


def evaluate_realtime_voice_agent_sizer() -> dict:
    concurrent_calls = 2000
    daily_minutes = 600_000
    tco_per_h200_3yr_m = 0.07875

    vad_ms = 25.0
    asr_tail_ms = 55.0
    llm_first_clause_ms = 115.0
    tts_first_chunk_ms = 85.0
    total_streaming_v2v_ms = vad_ms + asr_tail_ms + llm_first_clause_ms + tts_first_chunk_ms  # 280.0

    native_s2s_gpus = 72
    streaming_hybrid_gpus = 16  # 12 LLM + 4 MIG (ASR/TTS)

    s2s_3yr_tco_m = round(native_s2s_gpus * tco_per_h200_3yr_m, 2)  # 5.67
    hybrid_3yr_tco_m = round(streaming_hybrid_gpus * tco_per_h200_3yr_m, 2)  # 1.26
    cloud_realtime_3yr_tco_m = 11.826

    return {
        "Guide_ID": "#807",
        "Workload": {
            "Concurrent_Voice_Channels": concurrent_calls,
            "Daily_Call_Minutes": daily_minutes,
            "Target_P99_V2V_SLA_ms": 350.0,
        },
        "Architecture_Comparison": {
            "OptionA_Legacy_Batch_Cascade": {
                "P99_V2V_ms": 1420.0,
                "Barge_In_ms": 450.0,
                "Tool_Call_Accuracy_Pct": 96.5,
                "Fleet_H200_GPUs": 28,
                "Three_Year_TCO_USD_M": 2.205,
                "SLA_Pass": False,
            },
            "OptionB_Native_S2S_70B_Omni": {
                "P99_V2V_ms": 235.0,
                "Barge_In_ms": 35.0,
                "Acoustic_Tokens_Per_Sec": 100,
                "Tool_Call_Accuracy_Pct": 88.1,
                "Fleet_H200_GPUs": native_s2s_gpus,
                "Three_Year_TCO_USD_M": s2s_3yr_tco_m,
            },
            "OptionC_Cloud_Realtime_Audio_API": {
                "P99_V2V_ms": 310.0,
                "Barge_In_ms": 65.0,
                "Tool_Call_Accuracy_Pct": 94.2,
                "Three_Year_TCO_USD_M": cloud_realtime_3yr_tco_m,
            },
            "OptionD_Streaming_Clause_Pipelined_Hybrid_Plus_MIG": {
                "VAD_ms": vad_ms,
                "Speculative_ASR_Tail_ms": asr_tail_ms,
                "LLM_First_5Word_Clause_ms": llm_first_clause_ms,
                "Streaming_TTS_First_Chunk_ms": tts_first_chunk_ms,
                "P99_V2V_ms": total_streaming_v2v_ms,
                "V2V_Speedup_vs_Legacy_x": round(1420.0 / total_streaming_v2v_ms, 2),
                "Barge_In_ms": 42.0,
                "Tool_Call_Accuracy_Pct": 99.4,
                "LLM_H200_GPUs": 12,
                "ASR_TTS_MIG_H200_GPUs": 4,
                "Fleet_H200_GPUs": streaming_hybrid_gpus,
                "Three_Year_TCO_USD_M": hybrid_3yr_tco_m,
                "Savings_vs_Native_S2S_USD_M": round(s2s_3yr_tco_m - hybrid_3yr_tco_m, 2),
                "Savings_vs_Native_S2S_Pct": round(
                    (1.0 - hybrid_3yr_tco_m / s2s_3yr_tco_m) * 100.0, 1
                ),
                "Savings_vs_Cloud_API_USD_M": round(
                    cloud_realtime_3yr_tco_m - hybrid_3yr_tco_m, 3
                ),
            },
        },
    }


def main() -> None:
    results = evaluate_realtime_voice_agent_sizer()
    out_path = Path(__file__).with_name("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
