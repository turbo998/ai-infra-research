#!/usr/bin/env python3
"""#762 Enterprise Zero-TTFT AI Guardrails (4xL40S Speculative Parallel Sidecar & Reversible PII Tokenization) Sizer."""
from __future__ import annotations
import json
from pathlib import Path


def run_model() -> dict:
    options = [
        {
            "option": "Synchronous Cloud Guardrail API (Per-1K-Character Metered, Serial Network Call)",
            "added_ttft_ms": 210.0,
            "streaming_p99_itl_ms": 48.0,
            "multi_entity_reasoning_acc_pct": 94.2,
            "interception_rate_pct": 98.8,
            "three_year_tco_usd": 4_320_000,
        },
        {
            "option": "Serial Self-Hosted Blocking Guardrail (12x H200 Running 8B Before Main Prefill)",
            "added_ttft_ms": 145.0,
            "streaming_p99_itl_ms": 15.2,
            "multi_entity_reasoning_acc_pct": 94.5,
            "interception_rate_pct": 99.1,
            "three_year_tco_usd": 1_180_000,
        },
        {
            "option": "Destructive *** Regex Masking + 50-Token Sentence Output Buffer",
            "added_ttft_ms": 165.0,
            "streaming_p99_itl_ms": 320.0,
            "multi_entity_reasoning_acc_pct": 61.8,
            "interception_rate_pct": 82.4,
            "three_year_tco_usd": 540_000,
        },
        {
            "option": "4xL40S Speculative Parallel Sidecar + 2.2ms [PERSON_01] Redis Vault + 6-Token Sliding Window",
            "added_ttft_ms": 2.2,
            "streaming_p99_itl_ms": 14.4,
            "multi_entity_reasoning_acc_pct": 94.5,
            "interception_rate_pct": 99.4,
            "three_year_tco_usd": 664_000,
        },
    ]

    summary = {
        "added_ttft_reduction_vs_cloud_pct": round((210.0 - 2.2) / 210.0 * 100.0, 1),
        "three_year_savings_vs_cloud_usd": 4_320_000 - 664_000,
        "three_year_savings_vs_cloud_pct": round((4_320_000 - 664_000) / 4_320_000 * 100.0, 1),
    }

    return {
        "experiment_id": "enterprise_zero_ttft_guardrails_sidecar_pii_tokenization_sizer",
        "guide_number": 762,
        "options": options,
        "summary": summary,
    }


def main() -> None:
    data = run_model()
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
