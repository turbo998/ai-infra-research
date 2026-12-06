# Enterprise Agent Code & Tool Execution Sandbox Selection & Capacity Sizing Guide: `Shared-Kernel Docker` vs. `Cloud Sandbox SaaS (E2B / Modal $5.18M)` vs. `Self-Hosted Firecracker / Kata CoW Snapshot MicroVMs (110ms · 24 Nodes · $0.43M)`

> **Language / 语言**: [简体中文](./enterprise-agent-sandbox-firecracker-kata-gvisor-e2b-microvm-sizer-faq.md) | **English** · [📱 Interactive H5 Study Lab](../h5/agent-sandbox-firecracker-kata-gvisor-e2b-microvm-lab.html) · [🧮 HTML Interactive Sizer](../reports/enterprise-agent-sandbox-firecracker-kata-gvisor-e2b-microvm-sizer.html) · [🃏 7-Card 4:5 Benchmark Deck](../reports/enterprise-agent-sandbox-firecracker-kata-gvisor-e2b-microvm-sizer-cards.html) · [🐍 Reproducible Python Model](../../experiments/enterprise_agent_sandbox_firecracker_kata_gvisor_e2b_microvm_sizer/README.md)

![Enterprise Agent Code & Tool Execution Sandbox Summary](../../assets/svg/enterprise-agent-sandbox-firecracker-kata-gvisor-e2b-microvm-sizer-faq-summary.svg)

---

## 1. Executive Summary (3-Minute Read)

| Dimension | Option A: Standard Shared-Kernel `Docker / containerd` | Option B: Commercial Cloud Sandbox SaaS (`E2B / Modal / Daytona Cloud` @ `$0.08/sandbox-hr`) | Option C (Recommended): **Self-Hosted Bare-Metal K8s + `Firecracker / Kata Containers` (`KVM VT-x` Isolation + `110ms` CoW Snapshot Clone + `280MB` Delta RAM)** |
| :--- | :--- | :--- | :--- |
| **Target Scenario** | Trusted static internal scripts only (**unsafe for untrusted LLM-generated code!**) | `<100` concurrent external sessions without sensitive internal DB access | **Enterprise SWE coding agents (`#758`), data-analysis Code Interpreters, and DevOps automation (`5,000` concurrent active sandboxes · `400` spawns/s · `1.8M` sandbox-hrs/mo)** |
| **Host Kernel Escape Protection** | **`0%` (High Risk! Shares host Linux kernel & `350+` syscalls with untrusted agent code)** | Hardware MicroVM isolation (but internal CSVs/code leave corporate VPC) | **`100%` Hardware `KVM VT-x` Isolation (dedicated guest Linux kernel per session, 100% inside corporate intranet)** |
| **Spawn + Library Import Latency** | `450 ms` (`180ms` container start + `270ms` cold `import pandas, numpy`) | `150 ms` (+ `1,200ms` WAN upload for internal data files) | **`110 ms` (`25.5×` faster than `2,800ms` cold VM boot! Clones a golden VM snapshot where `pandas/playwright` are already imported in RAM!)** |
| **Physical RAM per `2.0 GB` Sandbox** | `520 MB` | Billed at full `2.0 GB` tier | **`280 MB` unique dirty pages! (`1.72 GB` OS + Python library pages are shared read-only across all 220 MicroVMs via `mmap(MAP_PRIVATE)` CoW — `7.1×` density!)** |
| **Fleet for `5,000` Sandboxes & 3-Yr TCO** | `36` CPU nodes (rejected by security audit) | `0` self-hosted nodes · **`$5.18M` 3-Yr SaaS Bill** (or `160` CPU nodes = `$2.88M` without CoW) | **`24` Dual-Socket `128-Core / 256GB` CPU Nodes (`-85.0%` nodes vs. unshared VMs) · `$0.43M` 3-Yr TCO (`$4.75M / -91.7%` saved vs. Cloud SaaS)** |

> **Architect's Takeaway**: Executing LLM-generated Python/Bash code inside standard `Docker` containers exposes the host Linux kernel to container-escape exploits triggered by indirect prompt injection, while commercial cloud sandboxes (`E2B / Modal`) cost **`$5.18M` over 3 years** at `5,000` concurrent sessions (`1.8M` sandbox-hours/month). By deploying **`Firecracker / Kata Containers` on bare-metal K8s with `userfaultfd` Copy-on-Write (`CoW`) Memory Snapshot Cloning**: **(1) a golden template MicroVM** boots once with `pandas, numpy, matplotlib, sklearn, playwright` pre-imported in RAM and freezes its memory image; **(2) each new agent session clones that snapshot via `mmap(MAP_PRIVATE)` in `110ms` (`25.5×` faster than `2,800ms` cold boot)**; and **(3) all 220 MicroVMs on a host share the `1.72 GB` read-only library pages**, consuming only **`280 MB` of private dirty heap RAM per sandbox (`7.1×` density gain)**—fitting all `5,000` hardware-isolated sandboxes onto just **`24` CPU servers (`$0.43M` 3-yr TCO, saving `$4.75M / -91.7%`)**.

---

## 2. Quantitative CoW Memory Density & Node Sizing Math (`5,000` Concurrent Sandboxes)

1. **Physical RAM Footprint per Host ($N_{\text{vm}} = 220$ MicroVMs/Node)**:
   $$M_{\text{host}} = M_{\text{shared\_golden}} + N_{\text{vm}} \times M_{\text{dirty\_delta}} = 1.72\text{ GB} + 220 \times 0.28\text{ GB} = \mathbf{63.32\text{ GB}} \ll 256\text{ GB Host RAM}$$
2. **Fleet Reduction (`160 → 24` Bare-Metal CPU Servers)**:
   With `14%` average active CPU duty cycle per interactive coding/data session, a 128-core (`256-vCPU`) dual-socket server hosts **`210–220` concurrent MicroVMs**, reducing the fleet from `160` nodes (unshared `2.0 GB` cold VMs) to **`24` nodes (`-85.0%`, `$432,000` 3-yr TCO)**.

---

## 3. Pre-Production Checklist

- [ ] Pre-import heavy Python data/automation libraries (`pandas`, `numpy`, `scipy`, `matplotlib`, `playwright`) inside the golden MicroVM before taking the `vm.mem` snapshot to eliminate the `270–600ms` cold `import` tax on every agent turn.
- [ ] Block `169.254.169.254` (cloud metadata IMDS) and internal K8s control-plane CIDR ranges at the host `tap` interface via eBPF filters.
- [ ] Destroy ephemeral dirty memory pages and overlay filesystems within `5ms` of session completion.
