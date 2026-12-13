# Experiment `#957`: Enterprise Realtime Voice Agent Selection (`Realtime API` vs. `Streaming Cascade` vs. `Native Omni`) & `245ms TTFA` Sizer

Reproducible analytical model for `#957` (`#572` H5 Lab): evaluates a `2,000`-line contact-center voice platform using `WebRTC Opus + Silero VAD + 6-Token Clause-Streaming Cascade` (`8× L40S` for `SenseVoice/Whisper + CosyVoice2` and `16× H200` for `SGLang`), cutting `P95 TTFA` `10×` (`2,450 ms → 245 ms`) and reducing 3-year TCO from `$6.80M` to `$1.52M` (`-$5.28M / -77.6%`).

```powershell
python experiments\enterprise_realtime_voice_agent_webrtc_ttfa_957\run.py
python -m unittest tests\test_enterprise_realtime_voice_agent_webrtc_ttfa_957.py
```
