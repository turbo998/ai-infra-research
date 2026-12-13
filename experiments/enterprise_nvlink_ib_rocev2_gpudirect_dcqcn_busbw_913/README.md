# Experiment `#913`: Enterprise AI Network (`NVLink` vs. `IB/RoCEv2`), `GPUDirect RDMA`, `DCQCN` & `busbw` Sizer (`#528` H5)

Reproducible analytical model evaluating Scale-Up (`900–1,800 GB/s NVLink`) vs. Scale-Out (`50 GB/s 400G RDMA`), BIOS `PCIe ACS` impact on GPUDirect RDMA (`12.8 → 46.8 GB/s busbw`, `3.66×`), `ECN (150–600 KB) << PFC XOFF (1,250 KB)` switch buffer watermarks, and 2-Tier Rail-Optimized RoCEv2 + `NCCL PXN` vs. 3-Tier InfiniBand (`-46.9%` network BOM, `$4.96M` total 3-year savings on a 512-GPU cluster).

```bash
python experiments/enterprise_nvlink_ib_rocev2_gpudirect_dcqcn_busbw_913/run.py
```
