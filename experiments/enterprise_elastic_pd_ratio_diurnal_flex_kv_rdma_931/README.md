# Experiment `#931`: Enterprise Diurnal Elastic PD Disaggregation (`25% Flex Nodes`) & Cross-Node KV RDMA Bandwidth Sizer

Reproducible analytical model for `#931` (`#546` H5 Lab): evaluates diurnal `P:D` ratio inversion (`20P:12D` daytime `16K` RAG vs. `12P:20D` nighttime `4K` CoT), `200ms` zero-reload `Flex` dual-role node switching, and `MLA FP8` cross-node KV RDMA bandwidth (`35.1 GB/s`, `0.38ms` exposed handoff).

```powershell
python experiments\enterprise_elastic_pd_ratio_diurnal_flex_kv_rdma_931\run.py
python -m unittest tests\test_enterprise_elastic_pd_ratio_diurnal_flex_kv_rdma_931.py
```
