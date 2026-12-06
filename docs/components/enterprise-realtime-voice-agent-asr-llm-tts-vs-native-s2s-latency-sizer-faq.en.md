# Enterprise Real-Time Duplex Voice Agent (`Cascaded ASR+LLM+TTS` vs. `Native S2S` vs. `Streaming Clause-Pipelined Hybrid on MIG`) Selection & Capacity Sizer Guide (#807)

> **Language / 语言**: [简体中文](./enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer-faq.md) | **English** · [📱 Launch Interactive H5 Study Lab](../h5/realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-lab.html) · [🧮 Launch Standalone HTML Sizer](../reports/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer.html) · [🃏 View 7-Card 4:5 Benchmark Deck](../reports/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_realtime_voice_agent_asr_llm_tts_vs_native_s2s_latency_sizer/README.md) · [Back to Master Catalog](../full-catalog-en.md)

![Enterprise Real-Time Duplex Voice Agent Cascaded vs Native S2S vs Streaming Clause-Pipelined Hybrid Sizer Summary](../../assets/svg/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Architect Briefing)

| Evaluation Dimension | Option A: Legacy Turn-Based Cascade (`Batch Whisper ➔ Full LLM ➔ Batch TTS`) | Option B: End-to-End Native Speech-to-Speech (`Native S2S / Omni 70B` · Acoustic Tokens) | Option C: Commercial Cloud Realtime Audio API (`$0.018–$0.06/min`) | Option D: **Streaming Clause-Pipelined Hybrid (`TEN-VAD + Streaming ASR Speculative Prefill + 5-Word First-Clause LLM + Streaming RVQ TTS on MIG`)** ✅ |
|---|---|---|---|---|
| **Target Voice Workload** | **`2,000` concurrent full-duplex customer-service voice calls** (`600,000 min/day`, `P99 V2V ≤ 350ms`, barge-in `< 60ms`, `100%` accurate CRM tool calls) | Same (`12.5 Hz × 8 RVQ` audio tokens processed directly inside a `70B` Omni LLM) | Same (fully managed cloud WebRTC audio API) | Same (incremental ASR pre-fills LLM KV Cache while user speaks; first `4–6` LLM words immediately stream into `CosyVoice2 / Fish-Speech` on `H200 MIG`) |
| **Voice-to-Voice Latency (`P99 V2V`)** | **`1,420 ms` ❌** (`480ms` ASR + `520ms` LLM + `420ms` TTS) | **`235 ms` ✅** | **`310 ms` ✅** | **`280 ms` ✅ (`25ms VAD + 55ms ASR tail + 115ms LLM first-clause + 85ms TTS first-chunk` — `5.07×` faster than legacy!)** |
| **Full-Duplex Barge-In & Compliance Audit** | `450 ms` ❌ / 100% text audit | **`35 ms` ✅** / **Opaque acoustic tokens lack deterministic pre-audio PII/compliance blocking** ⚠️ | `65 ms` / Cloud-hosted | **`42 ms` ✅ / `100%` deterministic text audit & pre-TTS guardrail blocking** ✅ |
| **Strict CRM/ERP Tool-Calling Accuracy** | `96.5%` | **`88.1%` ❌** (acoustic token co-training degrades strict multi-step schema/number accuracy) | `94.2%` | **`99.4%` ✅ (uses pure text LLM + `XGrammar` `38μs` constrained JSON bitmasking `#803`)** |
| **Fleet Required for `2,000` Concurrent Calls** | `28× H200` (fails latency SLA) | **`72× H200` ❌** (`100` audio tokens/s inflates KV Cache & decode bandwidth **`4.5×`**) | Cloud SaaS | **`16× H200` ✅ (`12` text LLM GPUs + `4` GPUs partitioned into `28× 1g.18gb MIG` slices for ASR/TTS · `-77.8%` vs. S2S)** |
| **3-Year Total Cost of Ownership (TCO)** | `$2.21M` (unusable SLA) | **`$5.67M`** (`72× H200`) | **`$11.83M` ❌** | **`$1.26M` ✅ (Saves `$4.41M / -77.8%` vs. Native S2S, `-$10.57M / -89.3%` vs. Cloud API)** |

---

## 2. Core Architectural Deep Dive: Why `Native S2S` Costs `4.5×` More GPUs & How 4-Stage Micro-Chunk Pipelining Hits `280ms` V2V

### Q1: Why does End-to-End `Native S2S` burn `72× H200` (`$5.67M`) vs. `16× H200` (`$1.26M`) for `2,000` concurrent voice calls?
Human speech averages `3` text tokens/sec, whereas neural audio codecs (`Mimi / EnCodec`) emit **`25–100` acoustic tokens/sec (`10×–30×` more tokens)**! Processing raw acoustic tokens inside a `70B` transformer inflates KV Cache footprint and decode step frequency by **`4.5×`** while degrading strict CRM function-calling accuracy from `99.4%` to `88.1%`.

### Q2: How does the 4-Stage Streaming Clause-Pipelined Hybrid achieve `280ms` P99 V2V?
1. **Speculative Streaming ASR Prefill (`55ms` tail)**: Incremental `Parakeet/Zipformer` transcripts pre-fill the LLM KV Cache *while the user is still speaking*; when `TEN-VAD` detects end-of-turn (`25ms`), only the final words need Prefill (`55ms`).
2. **5-Word First-Clause LLM Streaming (`115ms`)**: The LLM streams the opening `4–6` words up to the first comma/pause (`115ms`) directly into TensorRT `CosyVoice2 / Fish-Speech` on `H200 MIG` (`85ms` first audio packet), yielding **`25 + 55 + 115 + 85 = 280 ms` P99 V2V** on just **`16× H200` (`$1.26M`)**.

---

## 3. Quantitative Decision Matrix (`2,000` Concurrent Calls · `600,000` Min/Day)

| Metric | Option A: Legacy Batch Cascade | Option B: `Native S2S (70B)` | Option C: Cloud Realtime API | Option D: **Streaming Clause-Pipelined Hybrid (`MIG`)** ✅ |
|---|---|---|---|---|
| **`P99` Voice-to-Voice Latency (`V2V`)** | `1,420 ms` ❌ | **`235 ms` ✅** | `310 ms` ✅ | **`280 ms` ✅ (`5.07×` faster than legacy)** |
| **Full-Duplex Barge-In Cut-Off** | `450 ms` ❌ | `35 ms` ✅ | `65 ms` | **`42 ms` ✅** |
| **CRM Tool-Calling Accuracy** | `96.5%` | `88.1%` ❌ | `94.2%` | **`99.4%` ✅ (`XGrammar` constrained)** |
| **Total Fleet & 3-Year TCO** | `28× H200` (`$2.21M` ❌) | `72× H200` (`$5.67M`) | Cloud (`$11.83M` ❌) | **`16× H200` (`$1.26M` · Saves `$4.41M` vs. S2S)** |

---

## 4. Pre-Production Solution Architect Checklist

- [ ] **1. Trigger Streaming TTS on the First `4–6` Word Clause (`115ms`)**: Never wait for a full paragraph before starting audio synthesis.
- [ ] **2. Pre-Fill LLM KV Cache Incrementally During User Speech**: Reduce post-VAD ASR + Prefill latency to `80ms` total (`25ms VAD + 55ms tail`).
- [ ] **3. Host Streaming `ASR` and `TTS` on `4× H200` Hardware `MIG` (`28× 1g.18gb`)**: Consolidate all speech peripherals with `0%` cross-tenant jitter.
