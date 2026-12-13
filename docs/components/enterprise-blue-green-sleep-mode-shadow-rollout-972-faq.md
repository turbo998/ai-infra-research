# 企业级推理服务灰度发布、异步影子流量（`Shadow Mirroring`）与 `Sleep Mode (0.6s 权重热切)` 零中断升级精算指南（`#972`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-blue-green-sleep-mode-shadow-rollout-972-faq.en.md`)](enterprise-blue-green-sleep-mode-shadow-rollout-972-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#587`)**: **[打开 Host DDR5 0.6s 权重热切计算器、蓝绿 vs 金丝雀 vs 异步影子流量矩阵与零断流滚动升级沙盘](../h5/blue-green-sleep-mode-shadow-rollout-972-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-blue-green-sleep-mode-shadow-rollout-972-sizer.html](../reports/enterprise-blue-green-sleep-mode-shadow-rollout-972-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-blue-green-sleep-mode-shadow-rollout-972-cards.html](../reports/enterprise-blue-green-sleep-mode-shadow-rollout-972-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [Serverless GPU 秒级冷启动 (`#963`)](enterprise-gpu-serverless-coldstart-rdma-broadcast-963-faq.md) · [AI 网关选型 (`#937`)](enterprise-ai-gateway-five-stack-gie-kv-router-937-faq.md)

![Enterprise Zero-Downtime Model Rollout & Sleep-Mode Flip Summary](../../assets/svg/enterprise-blue-green-sleep-mode-shadow-rollout-972-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

在传统微服务时代，做“蓝绿发布（Blue/Green Deployment）”只需多启几个几百 MB 的 CPU 容器；但在大模型时代，一套生产主力推理池动辄占用 **`32× H200 ($2.30M)`**。如果照搬传统互联网做法，架构师会撞上三大算力与可用性暗礁：
1. **“照搬 1:1 物理双集群蓝绿发布”需要常备双倍 `64× H200 ($4.61M)`，一半算力长年空转等发版**！
2. **“高峰期同步复制 100% 线上流量做影子比对（Live Synchronous Shadowing）”瞬间把 GPU 负载翻倍，直接打爆生产池触发全网超时**！
3. **“粗暴 `kubectl rollout restart` 重启 Pod”直接掐断正在持续吐字的 `60~120 秒` 长思维链 SSE 连接，造成用户对话半截报错**！

**三大黄金零中断升级铁律（免除双倍蓝绿冗余卡，仅需 `4` 张滚动过渡卡即 `36× H200`，0.6 秒极速回滚，3 年净省 `$2.02M / -43.8%`）**：
1. **用每台服务器自带的 `1 TB Host Pinned DDR5 内存` 充当免费的“绿区（Green Standby）”——开启 `vLLM / SGLang Sleep Mode (0.6s 显存权重热置换)`**：
   - 发版前，在后台以低优带宽将新版模型权重（`Model v2`）预加载进所有 GPU 节点的 **主机锁页内存（`Host Pinned DDR5`）**，此时线上 `Model v1` 在 `GPU HBM` 中继续 100% 满负荷服务，零影响！
   - 切换时，以 `4× H200`（`12.5%` 步长）为单位逐批摘流排空（Graceful Drain），调用 `vLLM /sleep` 接口释放 KV Cache 并将 `v1` 权重卸载回 DDR5，再以 **`110 GB/s` 的机内 `PCIe Gen5 x16` 线速** 在 **`0.6 秒`** 内将 `v2` 权重刷入 `GPU HBM` 原地唤醒！若线上指标异常，**`0.6 秒` 即可切回内存里的 `v1` 权重**，无需重拉容器或读盘！
2. **影子流量必须采用“网关 `5%` 异步采样写入 Kafka + 夜间闲置卡回放比对（`AsyncQueued Shadow Replay`）”**：
   - 严禁在白天高峰期实时双写两套大模型！由 `Envoy AI Gateway` 异步镜像 `5%` 生产请求写入消息队列，在低谷期用 `Model v2` 批量回放并自动跑 `Promptfoo` 胜率对比，**白峰期 `0` 额外 GPU 开销**！

| 评估指标（`32× H200` 生产推理池 · 每周模型/微调权重迭代发布） | ⛔ 传统 1:1 双集群物理蓝绿 + 同步影子流量 | ⚠️ 原地滚动重启 Pod (`kubectl rollout` 重新拉权重 210s) | ✅ `Host DDR5 预装 + Sleep Mode 0.6s 热切` + `12.5%` 滚动金丝雀 + 异步队列影子 (`36×H200`) | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **单批次版本切换 / 紧急故障回滚耗时** | `1.0 s`（切网关权重，但成本翻倍） | **`210.0 s`（回滚慢如蜗牛，故障窗口长）** | **`0.6 s`（`v1` 与 `v2` 权重同驻本机 `1 TB DDR5`，`PCIe Gen5` 秒级互换！）** | **兼具蓝绿的秒级回滚与滚动更新的省卡** |
| **发版期间在途长连接 (`SSE`) 断流率** | `0.0%` | `14.5%`（超 30s 宽限期被强杀） | **`0.0%`（网关按 `Active_Requests == 0` 排空信号精确摘流）** | **生产升级用户 100% 零感知** |
| **所需总 GPU 规模与 3 年总 TCO** | `64× H200`（**`$4.61M`**，100% 蓝绿冗余） | `40× H200`（`$2.88M`） | **`32 + 4 (滚动缓冲) = 36× H200`（`$2.59M`）** | **省去 `28` 张冗余卡，3 年净省 `$2.02M (-43.8%)`** |

---

## 🏗️ 二、`Host DDR5` 预装双版本权重 + `0.6s Sleep Mode` 滚动金丝雀与异步影子参考架构（Reference Architecture）

```mermaid
flowchart TB
    Traffic["生产在线流量 (100%)"] --> Envoy["1. Envoy AI Gateway 灰度与摘流控制面<br/>① 按 Header/Tenant 切 12.5% 金丝雀流量至新版分片<br/>② 异步旁路复制 5% 请求至 Kafka 影子队列 (0 高峰算力开销!)"]

    Envoy -->|"87.5% 稳态流量"| SliceA["分片 1~7 (28× H200 · 运行 Model v1)<br/>本机 1TB Host DDR5 已在后台静默预装好 Model v2 权重!"]

    Envoy -->|"12.5% 金丝雀流量"| SliceB["金丝雀分片 8 (4× H200 + 4× 过渡缓冲卡)<br/>① 排空在途 SSE 流 (0% 断流)<br/>② 触发 vLLM/SGLang Sleep Mode: 0.6 秒从本机 DDR5 刷入 Model v2!<br/>③ 若 P99 延迟或拒绝率异常，0.6 秒瞬时切回 DDR5 中的 v1!"]

    Envoy -.->|"5% 异步影子镜像"| Kafka["2. Kafka 影子回放队列 ➔ 低谷期批量跑 Model v2 + 14B 裁判对账"]
```

---

## ✅ 三、上线前核对清单（Pre-Production Checklist）

- [ ] **把 K8s Pod 的 `terminationGracePeriodSeconds` 从默认的 `30s` 调大至 `180s`（覆盖最长 DeepSeek-R1 思维链生成耗时）**，并在 `preStop` Hook 中先向 Envoy 发送摘流信号、轮询本地 `vllm:num_requests_running == 0` 后再退出或切换权重；
- [ ] **充分利用 8 卡 H200 服务器标配的 `1 TB ~ 2 TB` 主机内存**：将其规划为 **多版本模型权重热缓存池（`vLLM Sleep Mode Level-1`）**，彻底告别双倍买卡做物理蓝绿集群的奢侈浪费。
