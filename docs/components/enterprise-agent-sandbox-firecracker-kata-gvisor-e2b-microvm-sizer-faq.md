# 企业级智能体代码与工具执行沙箱（Agent Execution Sandbox）选型与容量算卡指南：`共享内核 Docker (逃逸高危)` vs. `商业云沙箱 API (E2B / Modal $518万)` vs. `自建 K8s Kata Containers / Firecracker MicroVM (内存快照 CoW 110ms 极速克隆 · 24台裸金属 $43万)`

> **Language / 语言**: **简体中文** | [English](./enterprise-agent-sandbox-firecracker-kata-gvisor-e2b-microvm-sizer-faq.en.md) · [📱 交互式 H5 精读页](../h5/agent-sandbox-firecracker-kata-gvisor-e2b-microvm-lab.html) · [🧮 HTML 交互容量计算器](../reports/enterprise-agent-sandbox-firecracker-kata-gvisor-e2b-microvm-sizer.html) · [🃏 7-Card 4:5 视觉评测卡](../reports/enterprise-agent-sandbox-firecracker-kata-gvisor-e2b-microvm-sizer-cards.html) · [🐍 可复核 Python 模型](../../experiments/enterprise_agent_sandbox_firecracker_kata_gvisor_e2b_microvm_sizer/README.md)

![企业级智能体代码与工具执行沙箱选型与容量算卡总结图](../../assets/svg/enterprise-agent-sandbox-firecracker-kata-gvisor-e2b-microvm-sizer-faq-summary.svg)

---

## 1. 核心结论卡片（Executive Summary · 3 分钟速读）

| 评估维度 | 方案 A：普通共享内核 `Docker / K8s Pod`（直接跑大模型生成的任意 Python / Bash / C 代码） | 方案 B：外部商业云沙箱 SaaS（`E2B / Modal / Daytona Cloud`，按 `$0.08/沙箱小时` 计费） | 方案 C（生产推荐）：**自建裸金属 K8s + `Firecracker / Kata Containers`（硬件 KVM 隔离 + `110ms` 内存快照写时复制 `CoW` 克隆 + `280MB` 增量内存高密混部）** |
| :--- | :--- | :--- | :--- |
| **适用业务场景** | 仅运行预先审计固定的只读内部脚本（**严禁运行大模型动态生成的不可信代码！**） | `<100` 并发会话、无内网数据库访问需求的互联网轻量 SaaS 原型 | **企业级代码智能体（SWE Agent）、数据分析 Code Interpreter、自动化运维 Bash 执行器（`5,000` 个并发活跃沙箱 · 峰值每秒新建 `400` 个沙箱 · 月消耗 `180万` 沙箱小时）** |
| **宿主机内核逃逸防护等级** | **`0%`（高危！共享宿主机 Linux 内核，`350+` 个系统调用直接暴露给恶意提示词注入生成的 Exploit 代码）** | 硬件级 MicroVM 隔离（但企业内部待分析的财务 CSV 表和代码库需传到外部公有云） | **`100%` 硬件级 `KVM VT-x` 虚拟化隔离（每个沙箱拥有独立 Guest 内核，且 `100%` 部署在企业内网安全区！）** |
| **沙箱启动 + 导入 `pandas/torch` 耗时** | `450 ms`（容器启动 `180ms` + Python `import pandas, numpy` 冷导入 `270ms`） | `150 ms`（云端预热快照，但加上跨公有云上传 CSV 数据文件需 `1.2s`） | **`110 ms`（比冷启动 VM `2,800ms` 快 `25.5×`！直接从“已执行完 `import pandas, playwright`”的内存快照做 `mmap(MAP_PRIVATE)` 零拷贝唤醒！）** |
| **单个 `2GB` 规格沙箱实际占用的物理内存** | `520 MB` | 云端按规格上限全额计费 | **仅 `280 MB` 独享脏页！（`1.72 GB` 基础操作系统与 Python 库内存页由全机 220 个 MicroVM 通过 `CoW` 只读共享唯一 1 份物理内存，密度提升 `7.1×`！）** |
| **承载 `5,000` 并发沙箱硬件与 3 年 TCO** | `36` 台 CPU 节点（存在全集群被横向打穿的合规一票否决风险） | `0` 自建节点 · 3 年 SaaS 账单 **`$518.4万`**（若不开启 CoW 自建传统 VM 则需 **`160` 台服务器 = `$288.0万`**） | **仅需 `24` 台双路 `128核 / 256GB` 裸金属 CPU 服务器（省机器 `-85.0%`）· 3 年总 TCO `$43.2万`（比云沙箱净省 `$475.2万 / -91.7%`）** |

> **架构师一句话定乾坤**：当大模型从“聊天机器人”进化为“能自己写 Python 分析财报 Excel、自己跑 Bash 排查服务器日志、自己起无头浏览器操作网页的行动智能体（Action Agent）”时，**决不能把大模型生成的不可信代码直接放进普通 `Docker` 容器里执行**——因为普通容器与宿主机共享同一个 Linux 内核，一条精心构造的间接提示词注入（Indirect Prompt Injection）就能让 Agent 生成一段利用内核漏洞或挂载命名空间的脚本，瞬间逃逸接管整台 K8s 宿主机！
> 然而，如果去买外部按秒计费的商业云沙箱（如 `E2B`，`5,000` 并发常驻月均 `180万` 小时，3 年高达 **`$518.4万`**），不仅财务吃不消，更无法访问企业内网数据库；而如果用传统虚拟机冷启动（每启一个 VM 加上 `import pandas, torch` 要花 **`2.8 秒`**、每个 VM 硬占 `2 GB` 内存需买 **`160` 台服务器**），体验和成本同样崩盘！
> 生产级唯一黄金解法是采用 **`Firecracker`（或 `Kata Containers` 配置 `cloud-hypervisor / firecracker`）微虚拟机 + 内存快照写时复制（Copy-on-Write Memory Snapshot）**：预先把一个已经启动好 Linux Guest 内核、且在 Python REPL 里 **提前执行完 `import numpy, pandas, matplotlib, sklearn, playwright`** 的黄金模板 MicroVM 冻结为内存镜像文件（`vm.mem`）；当第 1 到第 220 个 Agent 请求到来时，直接通过 `mmap(MAP_PRIVATE)` + `userfaultfd` 在 **`110 毫秒`（快 `25.5×`）** 内克隆出新沙箱，且 220 个沙箱 **100% 共享同一份物理只读代码页**，每个沙箱实际仅消耗 **`280 MB` 增量脏页内存**，使 **`24` 台标准 CPU 服务器（3 年仅 `$43.2万`）** 就能安全承载全部 `5,000` 个硬件隔离沙箱，3 年净省 **`$475.2万`（`-91.7%`）**！

---

## 2. 端到端 `110ms` 写时复制微虚拟机沙箱架构与容量手算公式（SA Sizer）

```mermaid
flowchart LR
    subgraph Golden["1. 黄金模板预热与内存冻结 (Golden Template Snapshot)"]
        T["模板 MicroVM 启动<br/>1. 精简 Guest Linux 内核 (18ms)<br/>2. Python 预执行 import pandas, numpy, torch...<br/>3. 冻结导出 1.72GB 只读内存镜像 (vm.mem)"] --> PC[["宿主机 Page Cache / NVMe<br/>(全机唯一 1 份 1.72GB 物理内存页)"]]
    end

    subgraph Clone["2. 400 次/秒 极速 CoW 克隆 (24× 双路 128核 CPU 节点 · 承载 5,000 并发)"]
        PC -->|"mmap(MAP_PRIVATE) + uffd 按需缺页加载<br/>克隆耗时仅 110ms (比 2.8s 冷启动快 25.5×!)"| VM1["Agent Sandbox #1 (KVM VT-x 硬件隔离)<br/>逻辑可见 2.0 GB 内存<br/>实际仅占 280 MB 私有脏页 (Delta RAM)!"]
        PC -->|"1.72GB 基础库页 100% 跨 VM 零拷贝共享"| VM220["Agent Sandbox #220<br/>单台 256GB RAM 宿主机轻松塞下 220 个 2GB 沙箱!<br/>(内存密度提升 7.1×, 服务器从 160 台压至 24 台)"]
    end

    subgraph Net["3. 零信任网络与文件系统白名单围栏"]
        VM1 & VM220 --> FW["eBPF 出口防火墙 + 临时 OverlayFS<br/>• 阻断连接内网元数据服务 (169.254.169.254)<br/>• 任务结束 5ms 立即销毁脏页，100% 零残留"]
    end
```

### 2.1 沙箱内存超分密度（CoW Memory Density）与 CPU 节点数手算公式
1. **为什么单台 `256 GB` 内存的宿主机能同时跑 `220` 个 `2 GB` 规格的 Python 数据分析沙箱？**
   - **传统非共享虚拟机（No CoW）**：每个沙箱独占分配 $M_{\text{logical}} = 2.0\text{ GB}$ 物理内存，单台 `256 GB` 宿主机（扣除系统预留后可用 `220 GB`）最多只能放 $220 / 2.0 = 110$ 个（含安全水位仅能放 **`32` 个**），承载 `5,000` 个并发沙箱需要 **`160` 台物理服务器（`$288.0万`）**！
   - **黄金快照写时复制（`CoW Snapshot` + `KSM`）**：
     所有从同一个黄金快照 fork 出来的沙箱，其 Guest OS 内核与已导入的 `pandas / numpy / scipy / playwright` 动态链接库代码段与只读数据段（占 $M_{\text{shared}} = 1.72\text{ GB}$）在物理 DDR5 中 **永远只有唯一 1 份副本**！每个沙箱仅在自己的任务处理 CSV 或生成图表时产生平均 $M_{\text{dirty}} = 0.28\text{ GB} \ (280\text{ MB})$ 的私有写时复制脏页：
     $$M_{\text{host}}(N_{\text{vm}}) = M_{\text{shared}} + N_{\text{vm}} \times M_{\text{dirty}} = 1.72\text{ GB} + 220 \times 0.28\text{ GB} = \mathbf{63.32\text{ GB}} \ll 220\text{ GB}$$
   - **CPU 超分手算**：由于 Agent 沙箱 `82%` 的生命周期都在等待大模型吐出下一段代码或等待外部查询返回（平均活跃 CPU 利用率仅 `14%`），单台双路 `128 物理核（256 vCPU）` 裸金属服务器可稳态承载 **`210 ~ 220` 个并发 MicroVM**，全集群 `5,000` 个并发沙箱仅需：
     $$N_{\text{nodes}} = \left\lceil \frac{5,000}{210} \right\rceil = \mathbf{24\text{ 台双路 CPU 服务器}} \quad (\text{3 年总 TCO 仅 }\mathbf{\$43.2\text{万}}\text{，省 }-85.0\%!)$$

---

## 3. 四大企业智能体沙箱隔离技术横向选型决策矩阵

| 沙箱技术路线 | 隔离边界与安全性 | 冷/热启动耗时 | Python 库预导入支持 | 单机可承载并发密度 (`256GB` 节点) | `5,000` 并发 3 年 TCO | 架构师选型裁决 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 普通 `Docker / containerd`** | **弱**（共享宿主机 Linux 内核，易遭内核提权逃逸） | `450 ms` (含 import) | 需每次重新 `import` | 高 (`250` 个) | `$38.0万` (合规一票否决) | **严禁用于执行大模型动态生成的不可信代码！** |
| **2. `gVisor (runsc)` (用户态内核拦截)** | **中高**（Go 语言实现用户态 Syscall 拦截） | `520 ms` | 不支持跨实例内存快照共享 | 中 (`110` 个，文件 I/O 慢 `3.2×`) | `$96.0万` | 适合无法开启硬件嵌套虚拟化的公有云普通 K8s 节点（但重度文件 I/O 与部分 C 扩展受限） |
| **3. 商业云沙箱 API (`E2B / Modal`)** | **强**（云端托管 Firecracker） | `150 ms` (+跨网传数据 `1.2s`) | 支持自定义模板 | 云端 Serverless | **`$518.4万`** | 适合早期外部小流量产品；**内网数据不出域或规模 `>300` 并发时必须转自建** |
| **4. 自建 `Firecracker / Kata` + `CoW` 内存快照（推荐）** | **⭐⭐⭐⭐⭐ 极强（硬件 `KVM VT-x` 独立内核）** | **`110 ms` (`25.5×`)** | **100% 预导入驻留只读共享页** | **极高 (`220` 个/机 · `280MB` 脏页)** | **`$43.2万` (`-91.7%`)** | **企业级 AI 编程、智能问数 Code Interpreter 与自动化 Agent 生产标准** |

---

## 4. 生产落地核对清单（Pre-Production Architecture Checklist）

- [ ] **必须在裸金属节点或开启嵌套虚拟化（Nested Virtualization `/dev/kvm`）的云主机上部署**：确保 `Firecracker / Kata` 走硬件 `KVM` 加速而非纯软件模拟。
- [ ] **构建业务专属“预热 `import` 黄金内存快照”**：每晚 CI 自动启动模板 VM，预先在全局命名空间执行高频重型库（`pandas, numpy, matplotlib, openpyxl, pypdf, playwright`）的导入，再调用 `Pause + CreateSnapshot` 导出内存页。
- [ ] **网络出口白名单与云元数据地址硬封禁**：在宿主机 `tap` 网卡挂载 eBPF/iptables 规则，100% 封死 `169.254.169.254`（云主机 IMDS 凭据服务）与内网 K8s `apiserver` IP，仅允许通过受控代理访问获批数据源。
