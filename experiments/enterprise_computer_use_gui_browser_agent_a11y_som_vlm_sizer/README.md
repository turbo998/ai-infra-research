# Experiment `#772`: Enterprise Computer-Use / GUI Agent & Headless Browser Fleet Sizer

Reproducible capacity & 3-year TCO model comparing **Commercial Browser Cloud SaaS (`$6.84M`)**, **Full-Screen `1080p` VLM Loop (`64× H200`)**, and **Dual-Path `82%` Pruned A11y-Tree (`8× H200` `32B`) + `18%` `OmniParser` Set-of-Marks VLM (`4× L40S` + `8× H200` `72B-VLM`) + 32-Node K8s Headless Browser Pool (`$1.61M`)** across `2,000` concurrent sessions (`150 steps/s`).

## Run

```bash
python experiments/enterprise_computer_use_gui_browser_agent_a11y_som_vlm_sizer/run.py
```
