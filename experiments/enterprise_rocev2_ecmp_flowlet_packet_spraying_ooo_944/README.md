# Experiment `#944`: Enterprise RoCEv2 Load Balancing (`Static ECMP` vs. `Flowlet DLB` vs. `Packet Spraying + Hardware OoO RDMA`) Sizer

Reproducible analytical model for `#944` (`#559` H5 Lab): quantifies the Balls-into-Bins `99.76%` collision probability of 8 elephant flows under static 5-tuple `ECMP` (`28.5 GB/s busbw`, `57.0%` line rate) vs. `4-QP` scaling (`36.8 GB/s`), `Flowlet DLB` (`42.4 GB/s`), and `Packet Spraying + NIC Hardware Out-of-Order RDMA` (`47.2 GB/s`, `94.4%` line rate, reclaiming `64× H200 = $4.61M`).

```powershell
python experiments\enterprise_rocev2_ecmp_flowlet_packet_spraying_ooo_944\run.py
python -m unittest tests\test_enterprise_rocev2_ecmp_flowlet_packet_spraying_ooo_944.py
```
