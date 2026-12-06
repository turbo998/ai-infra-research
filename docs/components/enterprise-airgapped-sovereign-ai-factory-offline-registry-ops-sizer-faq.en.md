# Enterprise Air-Gapped Sovereign AI Factory (`Classified / Defense / Core Banking`): Hermetic `Zarf / Hauler` OCI Bundles, Data-Diode Delta Sync & Capacity Sizer (#833)

> **Executive Summary (3-Minute Read)**: Operating a **`100%` physically disconnected (air-gapped) sovereign AI enclave (`64× H200` active workload)** via **ad-hoc manual USB/tarball sneakernet transfers** results in **`18.0-day` (`432-hour`) upgrade cycles**, a **`38.0%` rollout failure rate** (triggered by hidden `tiktoken / huggingface_hub` network calls and CUDA/driver mismatches), and forces organizations to reserve a **`50%` idle blue-green staging buffer (`96× H200` total = `$6.91M` GPU + `$1.95M` ops labor = `$8.86M` 3-year TCO)**. By architecting a **3-Stage Hermetic Air-Gapped AI Factory**—(1) **External `--network=none` Digital-Twin Pre-Flight Verification** (`HF_HUB_OFFLINE=1` + pre-compiled `FlashInfer` AOT caches + bundled `TIKTOKEN_CACHE_DIR`), (2) **Content-Addressed `Zarf / Hauler` OCI Delta Bundles** transferred across a hardware **Optical Data Diode** (shrinking weekly bundle size from `820 GB` to **`18.5 GB`**, `-97.7%`, and completing upgrades in **`45 minutes`**, `576×` faster), and (3) **Autonomous Enclave Control Plane (`Harbor + Nexus + Local HSM/PKI + ArgoCD`)** with atomic rolling updates—enterprises eliminate the `32× H200` idle staging buffer (`96 → 64× H200`, `-33.3%`), lift enclave availability to **`99.98%`**, and cut 3-year TCO from `$8.86M` to **`$4.61M` (saving `-$4.25M`)**.

![Enterprise Air-Gapped Sovereign AI Factory & Hermetic OCI Bundle Architecture](../../assets/svg/enterprise-airgapped-sovereign-ai-factory-offline-registry-ops-sizer-faq-summary.svg)

---

## 1. Executive Summary Card (Architect's Quick-Glance Matrix)

| Dimension | ⛔ Ad-Hoc Tarball Sneakernet + `32× H200` Staging Buffer | ⚠️ Internal Docker Registry Only (No Pre-Flight) | ✅ Hermetic Digital-Twin + Zarf/Hauler OCI Diode + ArgoCD (Target) | Architectural Gain & Operating Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **Upgrade Lead Time** | `18.0 days` (`432 hrs` courier/debug loop) | `4.5 days` (`108 hrs`) | **`45 minutes` (`0.75 hrs` automated diode ingest, `576×` faster)** | Enables weekly model/engine releases in classified enclaves |
| **Weekly Diode Bundle Size** | `820 GB` (full weight & image re-copy) | `410 GB` | **`18.5 GB` (OCI layer deduplication transfers only LoRA/binary deltas, `-97.7%`)** | Minimizes diode transfer & AV scan window |
| **First-Attempt Deploy Success** | `62.0%` (`38%` fail on hidden internet calls) | `81.0%` | **`100.0%` (verified in external `--network=none` digital twin first)** | Zero missing wheels, tokenizers, or CUDA libs |
| **Enclave Cluster Availability** | `96.40%` | `99.10%` | **`99.98%` (atomic rolling update + `15s` OCI tag rollback)** | Defense & central-bank grade uptime |
| **Provisioned Fleet & 3-Yr TCO** | **`96× H200`** (`64` active + `32` buffer, **`$8.86M`**) | `80× H200` (`$6.85M`) | **`64× H200` (`0` idle staging buffer, `$4.61M` 3-Yr TCO)** | **`-$4.25M` net savings (`-33.3%` GPUs)** |

---

## 2. Companion Interactive Tools & Reproducible Model

- 📱 **Interactive H5 Learning Lab**: [`docs/h5/airgapped-sovereign-ai-factory-ops-lab.html`](../h5/airgapped-sovereign-ai-factory-ops-lab.html)
- 🧮 **Standalone Production HTML Sizer**: [`docs/reports/enterprise-airgapped-sovereign-ai-factory-offline-registry-ops-sizer.html`](../reports/enterprise-airgapped-sovereign-ai-factory-offline-registry-ops-sizer.html)
- 📊 **7-Card 4:5 Visual Report**: [`docs/reports/enterprise-airgapped-sovereign-ai-factory-offline-registry-ops-sizer-cards.html`](../reports/enterprise-airgapped-sovereign-ai-factory-offline-registry-ops-sizer-cards.html)
- 🐍 **Reproducible Python Model**: [`experiments/enterprise_airgapped_sovereign_ai_factory_offline_registry_ops_sizer/run.py`](../../experiments/enterprise_airgapped_sovereign_ai_factory_offline_registry_ops_sizer/run.py)
