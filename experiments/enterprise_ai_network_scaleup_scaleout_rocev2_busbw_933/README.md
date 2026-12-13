# Experiment `#933`: Enterprise AI Fabric (`Scale-Up NVLink` vs. `Scale-Out IB/RoCEv2`), `GPUDirect RDMA` Zero-Copy, `DCQCN` Watermarks & `busbw` Sizer

Reproducible analytical model for `#933` (`#548` H5 Lab): evaluates BIOS `PCIe ACS` CPU-bounce degradation (`12.8` vs. `46.8 GB/s busbw`), lossless `ECN/PFC` buffer watermarks, `nccl-tests` `algbw/busbw` conversion, and 2-tier `8-Rail + PXN` BOM savings.

```powershell
python experiments\enterprise_ai_network_scaleup_scaleout_rocev2_busbw_933\run.py
python -m unittest tests\test_enterprise_ai_network_scaleup_scaleout_rocev2_busbw_933.py
```
