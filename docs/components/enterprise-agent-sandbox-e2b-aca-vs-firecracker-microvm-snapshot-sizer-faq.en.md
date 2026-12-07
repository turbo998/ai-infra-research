# Enterprise AI Agent Code & Browser Sandbox Selection: ACA Dynamic Sessions / E2B vs. Firecracker MicroVM Snapshot Sizer

> **Target Audience**: **Cloud & AI Solution Architects** designing secure execution environments for AI Code Interpreters, autonomous SWE agents, and Playwright/Computer-Use browser agents. This guide compares **shared-kernel `runc` Docker containers (vulnerable to kernel syscall escapes) and `12.5s` cold-boot VMs vs. managed cloud sandboxes (`Azure Container Apps Dynamic Sessions`, `E2B Cloud`) vs. a self-hosted `Firecracker MicroVM + userfaultfd Copy-on-Write (CoW) Memory Snapshot` pool**, proving why `12.5s` cold sandbox boot delays inflate upstream LLM agent sessions (`Little's Law`) to `48× H200` GPUs (`$3.46M`), whereas **restoring pre-imported Python/Chromium memory snapshots in `120ms` (`104×` faster) with `CoW` page sharing (`360 MB` unique RAM/sandbox, `-82.4%`)** shrinks the upstream agent LLM fleet to **`16× H200` (`$1.15M`, saving `$2.31M / -66.7%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级智能体代码执行与浏览器沙箱安全隔离选型指南](./enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#487`)**: [agent-sandbox-e2b-aca-vs-firecracker-microvm-lab.html](../h5/agent-sandbox-e2b-aca-vs-firecracker-microvm-lab.html)
> - **Standalone HTML Sizer**: [enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer.html](../reports/enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer-cards.html](../reports/enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer-cards.html)

![Enterprise Agent Sandbox Architecture Summary](../../assets/svg/enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer-faq-summary.svg)

---

## 1. Executive Summary (`2,400` Concurrent Active Sandboxes · `350 Spawns/s` Peak)

| Metric | ⛔ Anti-Pattern A: Shared-Kernel `runc` Docker | ⛔ Anti-Pattern B: Cold-Boot VM (`12.5s` Boot + Stalled GPU Hold) | ☁️ Option A: `Azure Container Apps Dynamic Sessions / E2B Cloud` | ✅ Option B (Recommended ≥`500` Sandboxes): `Firecracker MicroVM + 120ms CoW Snapshot Pool` |
| :--- | :--- | :--- | :--- | :--- |
| **Security Isolation Boundary** | ⛔ Shared host Linux kernel (escape risk) | ✅ Hardware VM | ✅ Hyper-V / Firecracker MicroVM | **✅ KVM hardware virtualization (`0.0%` host kernel sharing)** |
| **Sandbox Ready Latency (incl. `import pandas`)** | `1,800 ms` | `12,500 ms` | `150 ms–250 ms` | **`120 ms` (`uffd` lazy restore from pre-imported golden snapshot, `104×` faster)** |
| **Unique Host RAM / Sandbox** | `2,048 MB` | `2,048 MB` (`4.9 TB` total) | Per-session billing | **`360 MB` (`1.68 GB` base pages shared read-only via CoW, `-82.4%` RAM)** |
| **Upstream Agent `H200` Fleet & 3-Yr TCO** | `24× H200` (Unsafe) | `48× H200` (**`$3.46M`** due to `12.5s` boot wait) | `~$1.85M` (Best zero-ops `<300` concurrent) | **`16× H200` (`$1.15M`, saving `32× H200` / `-$2.31M` / `-66.7%`)** |

---

## 2. Production Landing Checklist

- [ ] **Never Run LLM-Generated Code in Standard `runc` Containers**: Enforce hardware virtualization boundaries (`Firecracker MicroVM`, `Kata Containers`, or `Azure Container Apps Dynamic Sessions`);
- [ ] **Pre-Imported Golden Memory Snapshots (`120ms`)**: Import heavy libraries (`pandas`, `numpy`, `playwright`) before taking the MicroVM memory snapshot and use `userfaultfd` CoW page sharing to cut per-sandbox RAM by `-82.4%`;
- [ ] **Zero-Trust Egress Filtering**: Block cloud metadata (`169.254.169.254`) and RFC1918 private intranet subnets at the MicroVM tap interface.
