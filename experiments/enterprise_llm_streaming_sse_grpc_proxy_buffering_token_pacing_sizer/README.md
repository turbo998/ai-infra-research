# Experiment `#696`: Enterprise LLM Streaming Transport (`HTTP/2 SSE` vs. `gRPC Bi-Di` vs. `WebSocket`), Reverse-Proxy Buffering Traps (`proxy_buffering` / `Nagle 40ms` / `Gzip`), `25ms` Token Pacing & `50K-Stream` Gateway Sizer

Reproducible analytical model quantifying why `12.8 ms` GPU `TPOT` degrades into `620.0 ms` client-perceived `P99 ITL` freezes under default reverse-proxy settings, and how `25ms / 3-token` adaptive pacing + Envoy/Higress `HTTP/2 SSE ↔ gRPC` cuts gateway vCPUs by `87.5%` and memory by `94.0%`.

## Run & Verify

```bash
python experiments/enterprise_llm_streaming_sse_grpc_proxy_buffering_token_pacing_sizer/run.py
python -m unittest tests/test_enterprise_llm_streaming_sse_grpc_proxy_buffering_token_pacing_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **Proxy Buffer Freeze Math**: A `4,096 B` default `proxy_buffering on` buffer swallows **`48` consecutive `85 B` SSE frames** ($48 \times 12.8\text{ ms} = \mathbf{614.4\text{ ms}}$ freeze).
- **Client-Perceived `P99 ITL` Recovery**: Drops from `620.0 ms` (`Scheme A`) to **`26.4 ms` (`23.48×` smoother, zero paragraph dumps)**.
- **50,000-Stream Gateway Footprint**: Slashes gateway footprint from `96 vCPUs / 70.0 GB RAM` (`Python` coroutine-per-stream) to **`12 vCPUs / 4.2 GB RAM` (`-87.5%` CPU, `-94.0%` RAM, saving `$483,840` over 3 years)**.
