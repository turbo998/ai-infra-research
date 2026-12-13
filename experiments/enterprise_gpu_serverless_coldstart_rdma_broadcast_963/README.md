# Experiment `#963`: Enterprise Serverless GPU Cold-Start (`OCI Pull` vs. `Dragonfly P2P` vs. `RDMA Peer Broadcast` vs. `CRIU`) Sizer

Reproducible analytical model for `#963` (`#578` H5 Lab): evaluates cutting `70B FP8` (`70 GB`) elastic scale-out cold-start `55.3×` (`210.0s → 3.8s`) via pre-warmed base images (`0.8s`), `46.8 GB/s` `GPUDirect RDMA` peer-to-peer HBM weight broadcast (`1.5s`), and cached `CUDA Graph` binaries (`1.5s`, or `1.4s` via local `CRIU + cuda-checkpoint`), reducing the warm idle buffer from `24× H200 ($1.73M)` to `4× H200 ($0.29M, saving -$1.44M / -83.3%)`.

```powershell
python experiments\enterprise_gpu_serverless_coldstart_rdma_broadcast_963\run.py
python -m unittest tests\test_enterprise_gpu_serverless_coldstart_rdma_broadcast_963.py
```
