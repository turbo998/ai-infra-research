# Experiment `#959`: Enterprise Coding Copilot & Autonomous `SWE-Agent` 3-Tier Fleet Sizer

Reproducible analytical model for `#959` (`#574` H5 Lab): evaluates a 3-tier private coding AI platform for `5,000` developers (`8× L40S` for `115 ms` `7B/14B PLD` `FIM` with `300 ms` keystroke debounce + `8× H200` for `Tree-sitter AST Repo-Map` Chat + `8× H200` for `235B/671B SWE-Agent` with `Firecracker` sandboxes), shrinking fleet from `96× H200 ($6.91M)` to `8× L40S + 16× H200 ($1.30M, saving -$5.61M / -81.2%)`.

```powershell
python experiments\enterprise_coding_copilot_swe_agent_3tier_959\run.py
python -m unittest tests\test_enterprise_coding_copilot_swe_agent_3tier_959.py
```
