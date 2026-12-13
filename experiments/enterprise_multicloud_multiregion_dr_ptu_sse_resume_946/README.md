# Experiment `#946`: Enterprise Multi-Cloud/Multi-Region Inference DR, Follow-the-Sun `PTU` Sharing & Stateless `SSE` Stream Resume Sizer

Reproducible analytical model for `#946` (`#561` H5 Lab): compares 1:1 passive warm standby (`128× H200 = $9.22M`) against a 3-region Follow-the-Sun Active-Active topology (`28 + 24 + 24 = 76× H200 = $5.47M`, saving `$3.75M / -40.7%`) with a `680 ms` first-token hedge and `85 ms` stateless `[Prompt + Y_1..k]` SSE stream resume (`99.995%` SLA, `0.0%` mid-stream drops).

```powershell
python experiments\enterprise_multicloud_multiregion_dr_ptu_sse_resume_946\run.py
python -m unittest tests\test_enterprise_multicloud_multiregion_dr_ptu_sse_resume_946.py
```
