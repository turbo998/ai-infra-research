from experiments.enterprise_realtime_voice_omni_audio_agent_infrastructure_sizer.run import (
    build_voice_omni_evaluation,
)


def test_voice_omni_audio_agent_infrastructure_sizer() -> None:
    data = build_voice_omni_evaluation()
    summary = data["summary"]
    archs = {a["option_id"]: a for a in data["architectures"]}

    assert summary["recommended_option"] == "D_hybrid_thinker_talker_12_5hz"
    assert summary["recommended_p99_v2v_ms"] == 280
    assert summary["recommended_h200_gpus"] == 24
    assert summary["gpu_reduction_pct_vs_naive_cascaded"] == 50.0
    assert summary["gpu_reduction_pct_vs_monolithic_70b_omni"] == 62.5
    assert summary["v2v_speedup_factor_vs_naive"] == 6.07

    opt_d = archs["D_hybrid_thinker_talker_12_5hz"]
    assert opt_d["meets_300ms_sla"] is True
    assert (
        opt_d["vad_endpoint_ms"]
        + opt_d["asr_or_codec_encode_ms"]
        + opt_d["llm_or_talker_ttft_ms"]
        + opt_d["tts_or_first_audio_frame_ms"]
        + opt_d["webrtc_jitter_ms"]
        == opt_d["p99_v2v_latency_ms"]
    )
    assert opt_d["tool_calling_accuracy_pct"] > archs["C_monolithic_70b_omni_25hz"]["tool_calling_accuracy_pct"]
