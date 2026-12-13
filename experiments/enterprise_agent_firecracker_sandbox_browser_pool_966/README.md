# Experiment `#966`: Enterprise Agentic Code Sandbox & Browser Execution Infrastructure (`Firecracker MicroVM` vs. `gVisor` vs. `Kata` vs. `Docker`) Sizer

Reproducible analytical model for `#966` (`#581` H5 Lab): evaluates a `500`-session concurrent agent sandbox fleet using `Firecracker Copy-on-Write (CoW)` memory snapshots (`125 ms` wakeup, `-68.3%` RAM footprint) and pooled `CDP BrowserContext` reset (`35 ms`), cutting 3-year sandbox infrastructure cost from `$2.16M` (`80` cold VM hosts) to `$0.60M` (`22` hosts, saving `-$1.56M / -72.2%`).

```powershell
python experiments\enterprise_agent_firecracker_sandbox_browser_pool_966\run.py
python -m unittest tests\test_enterprise_agent_firecracker_sandbox_browser_pool_966.py
```
