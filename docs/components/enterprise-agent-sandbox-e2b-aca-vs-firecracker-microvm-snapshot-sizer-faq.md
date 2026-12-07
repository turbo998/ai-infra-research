# 企业级智能体代码执行与浏览器沙箱（AI Code Interpreter / Computer-Use Sandbox）安全隔离选型指南：Azure Container Apps Dynamic Sessions / E2B vs. 自建 Firecracker MicroVM 快照池容量与 TCO 精算

> **导读 / 适用读者**：本文面向规划**企业级数据分析 Code Interpreter、SWE 自动化编程沙箱、无头浏览器网页操作（Computer-Use / Playwright Agent）与不可信代码安全执行底座**的 **Cloud & AI Solution Architect**。全文严格从**裸 Docker 容器共享宿主机内核逃逸反模式（`runc`）与传统虚拟机 `12.5 秒` 冷启动反模式 vs. 公有云托管沙箱（`Azure Container Apps Dynamic Sessions` / `E2B Cloud`）vs. 自建 `Firecracker MicroVM + userfaultfd 写时复制 (CoW) 内存快照克隆`**出发，彻底讲透：**为什么绝对不能用普通 Docker 容器运行大模型生成的代码（单次内核提权漏洞即打穿整台 K8s 宿主机），而传统虚拟机冷启动 + `import pandas/playwright` 耗时 `12.5 秒` 又会通过 Little's Law 把上游等待沙箱的 Agent 推理池膨胀至 `48× H200`（`$3.46M`）？如何通过“`Firecracker MicroVM` 硬件 KVM 隔离 + 预加载 Python/Chromium 黄金内存快照 `120ms` 极速恢复（快 `104×`）+ CoW 只读页共享（单沙箱独占内存从 `2,048 MB` 压至 `360 MB`，`-82.4%`）”，将上游 Agent 推理池从 `48× H200`（`$3.46M`）压降至 `16× H200`（`$1.15M`，3 年净省 `$2.31M / -66.7%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise AI Agent Code & Browser Sandbox Selection: ACA Dynamic Sessions / E2B vs. Firecracker MicroVM Snapshot Sizer](./enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#487`)**：[agent-sandbox-e2b-aca-vs-firecracker-microvm-lab.html](../h5/agent-sandbox-e2b-aca-vs-firecracker-microvm-lab.html)
> - **独立 HTML 计算器**：[enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer.html](../reports/enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer-cards.html](../reports/enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer-cards.html)

![Enterprise Agent Sandbox Architecture Summary](../../assets/svg/enterprise-agent-sandbox-e2b-aca-vs-firecracker-microvm-snapshot-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（`2,400` 路并发活跃沙箱 · 峰值 `350 次/秒` 沙箱拉起） | ⛔ 反模式 A：普通 `runc` Docker 容器（共享宿主机 Linux 内核） | ⛔ 反模式 B：传统冷启动 VM（`12.5s` 拉起 + 上游死占 HBM 等待） | ☁️ 方案 A：`Azure Container Apps Dynamic Sessions / E2B Cloud` | ✅ 方案 B（推荐 ≥`500` 并发沙箱）：`Firecracker MicroVM + 120ms CoW 内存快照池` |
| :--- | :--- | :--- | :--- | :--- |
| **多租户安全隔离边界** | ⛔ 共享宿主机内核（单 CVE 即容器逃逸） | ✅ 硬件虚拟化 | ✅ Hyper-V / Firecracker 强隔离 | **✅ KVM 硬件级独立 Guest 内核（`0.0%` 宿主机内核共享）** |
| **沙箱从创建到可执行 Python/Browser 延迟** | `1,800 ms`（含 `import pandas`） | `12,500 ms`（拖垮 Agent 交互体验） | `150 ms–250 ms`（预热池） | **`120 ms`（从预 `import` 完成的内存快照 `uffd` 按需缺页恢复，快 `104×`）** |
| **单沙箱实际占用的宿主机独占物理内存** | `2,048 MB` | `2,048 MB`（2400 路需 `4.9 TB`） | 按会话时长计费 | **`360 MB`（`1.68 GB` Python/Chromium 基底页全机 CoW 只读共享，省 `-82.4%`）** |
| **受沙箱启动等待连累的上游 `H200` 推理卡数** | `24× H200`（但不安全） | `48× H200`（**`$3.46M`**，因 `12.5s` 空等导致在途 KV 膨胀 `3×`） | 约 `$1.85M`（`<300` 并发免运维首选） | **`16× H200`（`$1.15M`，立省 `32× H200` / `-$2.31M` / `-66.7%`）** |

---

## 二、主流智能体沙箱隔离技术横向选型矩阵

| 评估维度 | **Azure Container Apps Dynamic Sessions** | **E2B (Open-Source / Cloud Firecracker)** | **Kata Containers + Firecracker / Cloud-Hypervisor** | **gVisor (`runsc` 用户态内核)** |
| :--- | :--- | :--- | :--- | :--- |
| **底层隔离机制** | **Hyper-V 硬件级轻量虚拟机边界** | **AWS Firecracker MicroVM + 内存快照** | **K8s 原生 CRI 接口对接 MicroVM** | 用户态拦截 Linux Syscall（无独立硬件 VM） |
| **原生库与 GPU/C 扩展兼容性** | `100%` 完整 Linux/Python 生态（内置 Jupyter REPL） | `100%` 完整 Linux 内核（支持 Headless Chrome / Desktop） | `100%` 完整 Linux 内核（无缝融入现有 K8s 集群） | 部分生僻系统调用或 `io_uring` 存在兼容损耗 |
| **最佳适用场景** | **Azure 云原生企业免运维首选（自带 Entra 认证与内网隔离）** | **AI Coding / Computer-Use 极速快照克隆标杆** | **自建 K8s 智算中心大规模私有化沙箱底座** | 纯 CPU 轻量脚本、无复杂内核模块依赖场景 |

---

## 三、生产落地 Checklist

- [ ] **红线禁令（严禁 `runc` 裸跑 Agent 代码）**：凡是执行大模型生成的 Python/Bash、解析外部不可信文件或运行无头浏览器的沙箱，**必须运行在硬件虚拟化边界（`Firecracker / Kata / Hyper-V Dynamic Sessions`）内**；
- [ ] **黄金内存快照预热（Pre-Imported Golden Snapshot）**：制作快照前先在 Guest VM 内执行完 `import numpy, pandas, matplotlib, playwright` 并启动好本地守护进程，再冻结内存生成 Snapshot，将冷启时间锁死在 **`<150ms`**；
- [ ] **零信任出网防火墙（Egress eBPF Filter）**：在沙箱虚拟网卡（Tap 设备）强制屏蔽 `169.254.169.254`（云主机元数据 IMDS）与全部 `10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16` 企业内网网段，仅允许通过白名单正向代理访问外部包源或授权 API。
