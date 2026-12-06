# Experiment #832: Enterprise AI4Science (`AlphaFold3 / Boltz-1`) MSA-Diffusion Sizer

Reproduces the quantitative metrics for Guide `#832` (`enterprise-ai4science-alphafold3-msa-storage-diffusion-gpu-sizer-faq.md`):
- **Disaggregated `MMseqs2-GPU` RAM-Disk Pool + Target `SHA-256` Cache**: Cuts MSA search from `420.0s` to **`8.5s` (`-98.0%`)**.
- **Dedicated Pairformer/Diffusion Pool (`50,000` Complexes/Day)**: Lifts H200 GPU MFU from `14.2%` to **`89.6%`**, speeds E2E complex prediction `16.3×` (`465.0s → 28.5s`), and shrinks fleet from `80× H200` (`$5.76M`) to **`18× H200` (`$1.30M`)**, saving **`$4.46M`** (`-77.5%`).
