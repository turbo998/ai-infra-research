# Experiment `#784`: Enterprise AI Scale-Out Networking (`RoCEv2` vs. `InfiniBand NDR/XDR` vs. `UEC`) & Lossless Tuning Sizer

Reproducible `algbw / busbw`, `PFC + ECN + DCQCN` buffer watermark, and 512-GPU BOM model comparing **Untuned Static-ECMP `RoCEv2` (`27.0 GB/s` `busbw`, `54.0%` efficiency, stranding `112× H200` = `$8.82M`)**, **Proprietary `400G InfiniBand NDR` (`47.1 GB/s`, `$6.46M` BOM)**, and **Tuned 8-Rail `400G RoCEv2` with Adaptive Packet Spraying + `ECN-First` (`46.4 GB/s` `busbw`, `92.8%` efficiency, `$3.78M` BOM)**.

## Run

```bash
python experiments/enterprise_rocev2_ib_uec_pfc_ecn_dcqcn_algbw_busbw_network_sizer/run.py
```
