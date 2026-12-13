# Experiment `#973`: Enterprise Cloud-Edge Hybrid AI Inference (`NVIDIA Jetson Orin / IGX / L4` Edge vs. Cloud `H200` Hub) Sizer

Reproducible analytical model for `#973` (`#588` H5 Lab): evaluates a `100`-site industrial/retail edge architecture resolving `85%` of routine camera/voice frames locally on `72W NVIDIA L4 / Jetson Orin` in `18 ms` (`100%` offline survival) and escalating `15%` low-confidence anomaly crops to a central `8× H200` hub (`12.0 → 1.4 Gbps` WAN `-88.3%`), cutting 3-year total TCO from `$4.03M` to `$1.47M` (`-$2.56M / -63.5%`).

```powershell
python experiments\enterprise_cloud_edge_hybrid_inference_l4_orin_973\run.py
python -m unittest tests\test_enterprise_cloud_edge_hybrid_inference_l4_orin_973.py
```
