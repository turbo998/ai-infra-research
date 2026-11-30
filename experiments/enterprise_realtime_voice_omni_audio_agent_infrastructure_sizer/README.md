# Enterprise Real-Time Full-Duplex Voice & Omni-Modal Agent Infrastructure Sizer (`#672`)

Reproducible analytical model evaluating **4 enterprise voice/audio agent serving architectures** for **1,000 concurrent full-duplex WebRTC/SIP customer service sessions** (`< 300 ms` Voice-to-Voice SLA):

1. **Option A (`A_naive_cascaded_http`)**: Naive sequential `Whisper-v3 ASR -> 70B Text LLM -> Sentence TTS` (`1,700 ms` P99 V2V, `48× H200`).
2. **Option B (`B_streaming_chunked_cascaded`)**: Streaming chunked cascaded pipeline with speculative VAD and clause-boundary TTS (`470 ms` P99 V2V, `32× H200`).
3. **Option C (`C_monolithic_70b_omni_25hz`)**: Monolithic `70B` Native Speech-to-Speech stepping at `25 Hz` audio frame rate (`340 ms` P99 V2V, `64× H200`).
4. **Option D (`D_hybrid_thinker_talker_12_5hz`)**: Dual-Brain **Thinker-Talker** Omni architecture (`12.5 Hz` Low-Frame-Rate Audio Codec + `9B` Real-Time Native Audio Talker + Asynchronous `70B` Reasoning/Tool-Call Thinker) achieving **`280 ms` P99 V2V**, **`38 ms` barge-in cancellation**, **`97.2%` tool-calling accuracy**, and **`24× H200 GPUs` (`$397,440/yr`, `$0.0066/min`)**.

## Run

```bash
python experiments/enterprise_realtime_voice_omni_audio_agent_infrastructure_sizer/run.py
pytest tests/test_enterprise_realtime_voice_omni_audio_agent_infrastructure_sizer.py
```
