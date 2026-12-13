# Enterprise Agentic Code Sandbox & Browser Execution Infrastructure (**`Firecracker MicroVM` vs. `gVisor` vs. `Kata` vs. `Docker`**) Sizer (`#966`)

> 🌐 **Language / 语言**: **[简体中文 (`enterprise-agent-firecracker-sandbox-browser-pool-966-faq.md`)](enterprise-agent-firecracker-sandbox-browser-pool-966-faq.md)** | **English**
> 📱 **Interactive H5 Study Lab (`#581`)**: **[Open 125ms Firecracker CoW Snapshot + 35ms CDP Browser Pool Calculator & 4-Sandbox Isolation Matrix H5 Lab](../h5/agent-firecracker-sandbox-browser-pool-966-lab.html)**
> 🧮 **Standalone Sizer**: **[enterprise-agent-firecracker-sandbox-browser-pool-966-sizer.html](../reports/enterprise-agent-firecracker-sandbox-browser-pool-966-sizer.html)** · **🃏 7-Card Visual Report**: **[enterprise-agent-firecracker-sandbox-browser-pool-966-cards.html](../reports/enterprise-agent-firecracker-sandbox-browser-pool-966-cards.html)**
> 🔗 **Related Deep Dives**: [Enterprise Coding Copilot & SWE-Agent (`#959`)](enterprise-coding-copilot-swe-agent-3tier-959-faq.en.md) · [Agent Protocols MCP/A2A (`#956`)](enterprise-mcp-a2a-tool-rag-obo-governance-956-faq.en.md)

![Enterprise Agentic Code Sandbox & Browser Pool Summary](../../assets/svg/enterprise-agent-firecracker-sandbox-browser-pool-966-faq-summary.svg)

---

## 📌 1. Executive Summary (3-Minute Architect Takeaways)

1. **Why Standard `Docker (runc)` Is Prohibited for LLM Code Execution and Why Cold VMs Cost `$2.16M`**:
   - Executing untrusted LLM-generated Python/Bash inside standard shared-kernel containers risks kernel-escape lateral movement, while spawning a cold VM + fresh Chromium process per task takes **`4,800 ms`** and **`2.4 GB` RAM** (`$2.16M / 3 yr` at `500` concurrent agent sessions).
2. **`Firecracker Copy-on-Write (CoW)` Memory Snapshot Pool (`125 ms` Wakeup) + `35 ms CDP BrowserContext` Pool (Saving `-$1.56M / -72.2%`)**:
   - Restoring a pre-warmed **`Firecracker MicroVM` snapshot** (with `pandas / numpy / matplotlib` already imported in memory) takes **`125 ms` (`38.4×` faster)** while sharing read-only memory pages across all `500` sandboxes via `mmap CoW`;
   - Pairing with **pooled Chromium processes reset in `35 ms` via `CDP Target.createBrowserContext`** and **Accessibility Tree (`AXTree`) extraction** cuts per-session physical RAM by **`68.3%` (`2,400 → 760 MB`)** and reduces 3-year sandbox infrastructure cost from `$2.16M` to **`$0.60M` (`-$1.56M / -72.2%`)**.

| Sandbox Technology | Security Isolation Boundary | Cold/Snapshot Startup | RAM Overhead & Compatibility | Best Enterprise Fit |
| :--- | :--- | :--- | :--- | :--- |
| **`Firecracker MicroVM` (`E2B` Architecture)** | **⭐⭐⭐⭐⭐ Hardware KVM + Dedicated Guest Kernel** | **`125 ms` (`CoW` Snapshot)** | **`5 MB` VMM · 100% Linux syscall compatibility** | **High-concurrency self-hosted Code Interpreter & `SWE-Agent` pools** |
| **`Azure Container Apps Dynamic Sessions`** | **⭐⭐⭐⭐⭐ Hardware Hyper-V Micro-Sandbox** | `< 200 ms` (Pre-warmed pool) | Managed serverless per-second billing | **Turnkey Azure-native enterprise code sandboxes** |
| **`gVisor` (`runsc`)** | ⭐⭐⭐ User-space syscall proxy | `400 ms` | `20%–40%` I/O penalty; partial syscall coverage | K8s nodes lacking `/dev/kvm` nested virtualization |
| **`Kata Containers`** | ⭐⭐⭐⭐⭐ Hardware KVM VM per Pod | `800–1,500 ms` | Full K8s CNI/CSI compatibility | Drop-in K8s Pod isolation for longer-lived jobs |

---

## ✅ 2. Pre-Production Checklist

- [ ] Isolate sandbox hosts in a **dedicated DMZ subnet with hard eBPF egress blocks on `169.254.169.254` (IMDS) and RFC1918 private CIDRs (`10.0.0.0/8`)**, and pre-import heavy Python libraries before taking the `Firecracker` base memory snapshot.
