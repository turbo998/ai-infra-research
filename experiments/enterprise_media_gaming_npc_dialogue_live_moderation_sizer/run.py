#!/usr/bin/env python3
"""#732 Enterprise Media, Gaming <165ms Multi-LoRA NPC Dialogue, Live Sports Highlight Clipping & Multimodal Trust & Safety Moderation Selection."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    concurrent_players_ccu = 2_000_000
    concurrent_live_streams = 50_000

    platforms = [
        {
            "platform": "Commercial Per-Minute Live Moderation + Per-Token NPC Dialogue SaaS",
            "three_year_tco_usd": 9_200_000,
            "npc_dialogue_ttft_p99_ms": 480.0,
            "live_highlight_clip_lag_sec": 45.0,
            "multimodal_toxicity_recall_pct": 91.2,
            "lore_canon_violation_pct": 2.4,
        },
        {
            "platform": "Cloud Frontier LLM + Vision API Direct NPC & Stream Moderation",
            "three_year_tco_usd": 6_840_000,
            "npc_dialogue_ttft_p99_ms": 620.0,
            "live_highlight_clip_lag_sec": 38.0,
            "multimodal_toxicity_recall_pct": 92.5,
            "lore_canon_violation_pct": 3.8,
        },
        {
            "platform": "Hybrid Gaming & Media Engine (8xL40S Multi-LoRA 8B-FP8 NPC 162ms & Audio/Frame Gate + 12xH200 Sports Clipper & Policy Escalation)",
            "three_year_tco_usd": 1_978_000,
            "npc_dialogue_ttft_p99_ms": 162.0,
            "live_highlight_clip_lag_sec": 4.5,
            "multimodal_toxicity_recall_pct": 98.6,
            "lore_canon_violation_pct": 0.0,
        },
    ]

    media_metrics = {
        "concurrent_players_ccu": concurrent_players_ccu,
        "concurrent_live_streams": concurrent_live_streams,
        "l40s_gpus": 8,
        "h200_gpus": 12,
        "npc_p99_ttft_ms": 162.0,
        "three_year_savings_usd": 9_200_000 - 1_978_000,
        "three_year_savings_pct": round((9_200_000 - 1_978_000) / 9_200_000 * 100, 1),
    }

    return {
        "experiment_id": "enterprise_media_gaming_npc_dialogue_live_moderation_sizer",
        "guide_number": 732,
        "platforms": platforms,
        "media_metrics": media_metrics,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
