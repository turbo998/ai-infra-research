# Experiment `#769`: Enterprise 50B-Token Data Curation, GPU Dedup & Post-Training (`Full SFT` vs. `LoRA+DPO` vs. `verl GRPO`) Sizer

Reproducible capacity, VRAM, and 3-year TCO model comparing a **Dedicated `48× H200` Training Silo (`CPU Spark` Dedup + `70B Full SFT` + Sync `PPO`)** against a **Zero-CapEx Nighttime Tidal Pipeline (`NVIDIA NeMo Curator` GPU MinHash/SemDeDup + `LoRA/DPO` + `verl` Disaggregated `16×H200 vLLM Rollout + 8×H200 FSDP Actor` `GRPO`)**.

## Run

```bash
python experiments/enterprise_data_curation_dedup_lora_dpo_grpo_posttraining_sizer/run.py
```
