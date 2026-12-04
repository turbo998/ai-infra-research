# Experiment `#778`: Enterprise Confidential AI & Zero-Trust GPU TEE (`Intel TDX + NVIDIA H200 CC-On`) Sizer

Reproducible capacity & 3-year TCO model comparing **Naive `H200 CC-On` (`-34.0%` throughput penalty from `9.23MB/step` SWIOTLB bounce-buffer logits copies, `48× H200`, `$3.78M`)** against **Tuned `TDX + H200 CC-On` with 100% On-GPU Token Sampling & Coalesced DMA (`-5.8%` overhead, `144 bytes/step`, `32× H200`, `$2.52M`)** at `300 QPS`.

## Run

```bash
python experiments/enterprise_confidential_ai_tee_h200_cc_tdx_encrypted_sizer/run.py
```
