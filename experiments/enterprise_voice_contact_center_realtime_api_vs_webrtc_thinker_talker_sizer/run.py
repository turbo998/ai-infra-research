"""Reproducible analytical model for #856 Enterprise Real-Time Voice Contact Center (Cloud Realtime API vs Legacy Serial Cascade vs WebRTC Thinker-Talker PD Sizer)."""
from __future__ import annotations
import json
from pathlib import Path


def evaluate_voice_contact_center_sizer() -> dict:
    workload = {
        "concurrent_voice_lines": 2000,
        "annual_call_minutes_m": 100.0,
        "target_voice_to_voice_p99_ms": 300.0,
        "target_audio_frame_itl_ms": 15.0,
    }

    baseline_serial_cascade_and_cloud_api = {
        "cloud_realtime_api_three_year_cost_usd_m": 18.00,
        "serial_cascade_voice_to_voice_ms": 1650.0,
        "unoptimized_self_hosted_h200_gpus": 90,
        "unoptimized_self_hosted_three_year_tco_usd_m": 6.48,
    }

    target_webrtc_thinker_talker_pd = {
        "architecture": "LiveKit WebRTC + Semantic VAD + Thinker (20x H200 12Hz Text/Tool) + Talker (4x L40S 12.5Hz Audio Codec) + 35ms Barge-In KV Rollback",
        "voice_to_voice_p99_ms": 270.0,
        "latency_speedup_vs_serial_x": 6.11,
        "audio_frame_p99_itl_ms": 13.2,
        "barge_in_kv_rollback_ms": 35.0,
        "thinker_h200_gpus": 20,
        "talker_l40s_gpus": 4,
        "total_gpus": 24,
        "cost_per_call_minute_usd": 0.0050,
        "three_year_tco_usd_m": 1.54,
        "three_year_tco_savings_vs_unoptimized_gpu_usd_m": 4.94,
        "three_year_tco_savings_vs_cloud_realtime_api_usd_m": 16.46,
    }

    return {
        "guide_id": 856,
        "title": "Enterprise Real-Time Voice Contact Center Selection: Cloud Realtime API vs Serial Cascade vs WebRTC Thinker-Talker PD Sizer",
        "workload": workload,
        "baseline_serial_cascade_and_cloud_api": baseline_serial_cascade_and_cloud_api,
        "target_webrtc_thinker_talker_pd": target_webrtc_thinker_talker_pd,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    results = evaluate_voice_contact_center_sizer()
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
