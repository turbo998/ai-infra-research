# Experiment `#698`: Enterprise AI Cluster Collective Hang Diagnosis (`PyTorch NCCL Flight Recorder`), Grey-Failure Straggler Detection (`PCIe x16→x4 / Thermal / Optical BER`) & `15s` Auto-Cordon SRE Sizer

Reproducible analytical model quantifying synchronous barrier straggler physics and collective hang recovery on a `512× H200` (`64-node`) cluster.

## Run & Verify

```bash
python experiments/enterprise_nccl_collective_hang_flight_recorder_straggler_isolation_sizer/run.py
python -m unittest tests/test_enterprise_nccl_collective_hang_flight_recorder_straggler_isolation_sizer.py
```

## Key Quantitative Outputs (`results.json`)

- **Root-Rank RCA & MTTR (`240 min → 1.25 min`, `192.0×` Faster)**: Replacing default `1,800s` `NCCL_TIMEOUT` + manual SSH binary-search bisecting with a **`45s` Watchdog + `12s` `NCCL Flight Recorder` sequence-ID lag analysis + `18s` Warm-Spare Swap** cuts MTTR to **`75 seconds`**.
- **Cluster Goodput & Recovered Compute (`512× H200`)**: Lifts effective cluster Goodput from `76.4%` to **`98.6%` (`+22.2 pts`)**, recovering the equivalent of **`113.7` H200 GPUs** and saving **`$7,418,240` over 3 years**.
