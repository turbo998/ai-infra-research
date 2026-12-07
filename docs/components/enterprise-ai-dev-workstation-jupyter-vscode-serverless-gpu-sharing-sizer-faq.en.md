# Enterprise AI Dev Workstation & Notebook GPU Governance Selection: Stateful GPU Pods vs. CPU IDE + Serverless GPU Dispatch Sizer

> **Target Audience**: **Cloud & AI Solution Architects** governing interactive R&D GPU clusters (`JupyterHub`, `Kubeflow Notebooks`, `VS Code Remote SSH`) for `200+` AI engineers and data scientists. This guide compares **binding `nvidia.com/gpu: 1` directly to stateful IDE pods (`80` concurrent sessions locking `80× H200` GPUs = `$5.76M` at just **`6.8%` average SM utilization** because engineers spend `93.2%` of their time editing code, inspecting dataframes, or in meetings) vs. a 3-Tier Decoupled R&D Architecture (`Always-On Stateless CPU IDE Pods [0 GPUs] + 8×L40S HAMi Soft-Sliced Interactive Debug Pool [40 × 12GB slices] + 12×H200 Ray/Modal/Runhouse Function-Level Ephemeral Execution Pool with 60s Idle Auto-Release`)**, lifting average GPU SM utilization to **`78.4%`** and shrinking the R&D dev fleet from `80× H200` (`$5.76M`) to **`12× H200 + 8× L40S = 20 GPUs` (`$1.06M`, saving `$4.70M / -81.6%`)**.
> - **中文伴侣版本 (Chinese Companion)**: [企业级 AI 算法研发与数据科学云开发工作站算力治理选型指南](./enterprise-ai-dev-workstation-jupyter-vscode-serverless-gpu-sharing-sizer-faq.md)
> - **Interactive H5 Learning Lab (`#499`)**: [ai-dev-workstation-jupyter-vscode-serverless-gpu-lab.html](../h5/ai-dev-workstation-jupyter-vscode-serverless-gpu-lab.html)
> - **Standalone HTML Sizer**: [enterprise-ai-dev-workstation-jupyter-vscode-serverless-gpu-sharing-sizer.html](../reports/enterprise-ai-dev-workstation-jupyter-vscode-serverless-gpu-sharing-sizer.html)
> - **7-Card 4:5 Visual Deck**: [enterprise-ai-dev-workstation-jupyter-vscode-serverless-gpu-sharing-sizer-cards.html](../reports/enterprise-ai-dev-workstation-jupyter-vscode-serverless-gpu-sharing-sizer-cards.html)

![Enterprise AI Dev Workstation GPU Governance Summary](../../assets/svg/enterprise-ai-dev-workstation-jupyter-vscode-serverless-gpu-sharing-sizer-faq-summary.svg)

---

## 1. Executive Summary (`200` AI Engineers · `80` Concurrent Open VS Code / Jupyter Sessions)

| Metric | ⛔ Anti-Pattern: Stateful `nvidia.com/gpu: 1` Bound to IDE Pod | ☁️ Option A: Nightly Pod Termination (`22:00` Kill) | ✅ Option B (Recommended): `Stateless CPU IDE + 8×L40S HAMi Debug + 12×H200 Function-Level Dispatch` | Architectural Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Average GPU SM Utilization** | `6.8%` (`93.2%` idle while typing/reading) | `14.5%` | **`78.4%` (`0` GPUs while editing; `H200` attached only during cell execution)** | **`11.5×` higher SM util** |
| **Developer IDE Session Persistence** | Persistent (at massive GPU cost) | ⛔ Kills unsaved REPL/SSH state | **✅ CPU IDE pod stays alive 24/7; remote GPU kernel attaches on demand** | **Zero developer friction** |
| **Interactive `pdb` Breakpoint Debugging** | Consumes a full `H200` | Consumes a full `H200` | **✅ `8× L40S` with `HAMi` provides `40 × 12GB` soft-sliced debug instances** | **Right-sized debugging** |
| **R&D Dev Fleet & 3-Year TCO** | `80× H200` (**`$5.76M`**) | `56× H200` (`$4.03M`) | **`12× H200 + 8× L40S = 20 GPUs` (`$1.06M`)** | **Saves `$4.70M` (`-81.6%`)** |

---

## 2. Production Landing Checklist

- [ ] **Never Bind Physical GPUs to Human IDE Pods**: Run all `VS Code Server / JupyterLab` UI containers on stateless CPU pods backed by shared POSIX storage;
- [ ] **2-Tier Remote Kernel & Function Dispatch**: Route interactive `pdb` breakpoint debugging to `8× L40S` (`HAMi` `12GB` slices) and dispatch heavy benchmark cells via `@remote_h200` (`Ray / Runhouse / Modal / Jupyter Enterprise Gateway`) to a shared `12× H200` pool with `60s` idle auto-release;
- [ ] **Reap by `DCGM_FI_DEV_GPU_UTIL`, Never by Allocated Memory**: Because `torch.cuda` caches allocated HBM indefinitely after a cell finishes, trigger `cuda-checkpoint` suspension whenever `DCGM_FI_DEV_GPU_UTIL < 2%` for `15` consecutive minutes.
