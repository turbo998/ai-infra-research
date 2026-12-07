# Experiment #856: Enterprise Real-Time Voice Contact Center (`Cloud Realtime API` vs. `Serial Cascade` vs. `WebRTC Thinker-Talker PD`) Sizer

Reproduces the quantitative metrics for Guide `#856` (`enterprise-voice-contact-center-realtime-api-vs-webrtc-thinker-talker-sizer-faq.md`):
- **Dual-Brain `Thinker (20× H200)` + `Talker (4× L40S)` over `LiveKit WebRTC` (`2,000` Concurrent Calls · `100M` Mins/Yr)**: Compresses voice-to-voice response latency **`6.11×` (`1,650ms → 270ms`)** with `13.2ms` audio frame ITL and `35ms` barge-in KV rollback.
- **Fleet & 3-Year TCO Impact**: Cuts serving hardware from `90× H200` (`$6.48M` monolithic 50Hz audio-token LLM) or `$18.00M` (Cloud Realtime API at `$0.06/min`) down to **`20× H200 + 4× L40S = 24 GPUs` (`$1.54M`, `$0.0050/min`, saving `$4.94M` vs. baseline GPU fleet and `$16.46M` vs. Cloud Realtime API)**.
