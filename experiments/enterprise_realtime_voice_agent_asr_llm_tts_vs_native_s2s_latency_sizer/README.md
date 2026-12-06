# Reproducible Model: Real-Time Duplex Voice Agent (`Cascaded` vs. `Native S2S` vs. `Streaming Hybrid + MIG`) Sizer (#807)

- **Chinese FAQ**: [`../../docs/components/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer-faq.md`](../../docs/components/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer-faq.md)
- **English FAQ**: [`../../docs/components/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer-faq.en.md`](../../docs/components/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer-faq.en.md)
- **Interactive H5 Study Lab**: [`../../docs/h5/realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-lab.html`](../../docs/h5/realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-lab.html)
- **Standalone Sizer**: [`../../docs/reports/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer.html`](../../docs/reports/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer.html)
- **7-Card Deck**: [`../../docs/reports/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer-cards.html`](../../docs/reports/enterprise-realtime-voice-agent-asr-llm-tts-vs-native-s2s-latency-sizer-cards.html)

## Reproduce
```bash
python experiments/enterprise_realtime_voice_agent_asr_llm_tts_vs_native_s2s_latency_sizer/run.py
python -m unittest tests/test_enterprise_realtime_voice_agent_asr_llm_tts_vs_native_s2s_latency_sizer.py
```
