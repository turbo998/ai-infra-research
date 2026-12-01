# 🏆【Historic Milestone #730】企业 2026–2027 跨代智算硬件与推理底座升级圣经（`Hopper H200 FP8` vs `Blackwell Ultra B300 288GB NVFP4` vs `AMD MI355X 288GB MXFP4` vs `70/30 跨代混搭`）：三道水位线跃迁、液冷机柜改造 ROI 与单百万 Token 成本直降 `3.0×`（`$0.042 → $0.014/1M`）精算指南

> **关联导航**：[English Version](./enterprise-milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer-faq.en.md) · [H5 交互精学页](../h5/milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer-cards.html) · [可复现实验](../../experiments/enterprise_milestone_730_h200_b300_mi355x_rubin_generational_tco_sizer/run.py)

![Historic Milestone #730 Generational GPU Fleet Upgrade & $0.014/1M Token Sizer](../../assets/svg/enterprise-milestone-730-h200-b300-mi355x-rubin-generational-tco-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（全库 `732` 篇双语指南 · `345` 套交互 H5 · `1,453` 套计算器/评测卡 · `738` 套定量模型）

| 智算硬件代际与架构方案 | 单卡显存与带宽 (`HBM`) | 原生微缩放精度与峰值算力 | 承载 `500 QPS` (`671B MoE + 70B`) 所需卡数 | 单机柜功率与散热门槛 | 单百万达标 Token 成本 (`$/1M`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA HGX H200（Hopper 成熟主力）** | `141 GB HBM3e` · `4.8 TB/s` | `FP8` (`1,979 TFLOPS`) | `68 张 H200` | `42 kW/柜`（风冷或冷板皆可） | `$0.042 / 1M`（基准） |
| **AMD Instinct MI355X（CDNA4 大显存单机王）** | `288 GB HBM3e` · `8.0 TB/s` | `MXFP4 / FP8` (`4,600+ TFLOPS`) | `32 张 MI355X` | `65 kW/柜`（混合风液/DLC） | `$0.021 / 1M`（降 `2.0×`） |
| **NVIDIA Blackwell Ultra GB300 NVL72 / B300** | `288 GB HBM3e` · `8.0 TB/s` | `NVFP4` (`15,000 TFLOPS`) | `20 张 B300` | `132 kW/柜`（强制全液冷改造） | `$0.015 / 1M`（降 `2.8×`） |
| **70/30 跨代异构混搭（存量风冷 `H200` 跑 Prefill/KV + 增量液冷 `B300/MI355X` 跑 `FP4` Decode）** | **`141G + 288G` 协同** | **`FP8 Prefill + NVFP4/MXFP4 Decode`** | **`24 张等效主力卡`** | **免除存量机房 `$4.2M` 砸墙改造** | **`$0.014 / 1M`（直降 `3.0×`）** |

**一句话架构师终极裁决**：
面对 `2026–2027` 年 `Blackwell Ultra B300 (288GB HBM3e, 8.0 TB/s, NVFP4)` 与 `AMD MI355X (288GB HBM3e, MXFP4)` 的上市，企业 CTO 与基础设施架构师最大的误区是 **“将存量还未折旧完的 `H200` 折价贱卖，并斥资 `$4.20M` 砸掉存量 `40 kW` 风冷机房强行改造成 `132 kW` 全液冷机房”**。最精明的跨代演进架构是 **“跨代 PD 角色解耦（Generational PD Disaggregation）”**：
1. **存量 `H200`（`141GB HBM3e` + 主机 `DDR5`）留守存量风冷机房**：专门承担 **Prefill 预填充与 L2/L3 长上下文 KV 缓存池**（Prefill 在 `FP8` 下算力利用率极高，且无需 `130 TB/s` 跨机柜铜背板）；
2. **仅在新建高密液冷专区（或云端租用）小规模引入 `B300 / MI355X (288GB)`**：专门承担受 HBM 容量与带宽双重卡脖子的 **`671B/1T+` 超大 MoE 与长思维链（Long-CoT）`NVFP4/MXFP4` Decode 生成池**（单卡 `288GB` + `4-bit` 权重使 `671B` 权重仅占 `~340 GB`，单台 8 卡机器即可全量放下满血 `671B` 并留出 `1.9 TB` HBM 给 KV Cache！），将全平台单百万达标 Token 成本从 `$0.042` 压至 **`$0.014 / 1M`（再降 `3.0×`）**，立省 **`$4.20M`** 机房基建改造费！

---

## 二、 跨代三道水位线（显存 · 带宽 · 算力）位移手算表

1. **第一道水位线（显存容量 $M_{\text{HBM}}$）**：`671B MoE` 在 `FP8` 下权重需 `671 GB`（至少需 8 张 `141GB H200` 才勉强装下，KV 余量紧张）；而在 `B300 / MI355X` 的硬件微缩放 **`NVFP4 / MXFP4` + `288 GB HBM3e`** 下，权重压缩至 **`~336 GB`**，而单机 8 卡总显存高达 **`2,304 GB`**，扣除权重后净剩 **`1,968 GB`** 纯 KV 显存（单机并发槽位暴增 **`4.8×`**）！
2. **第二道水位线（HBM 带宽与最低 `TPOT`）**：单卡 HBM 带宽从 `H200` 的 `4.8 TB/s` 跃升至 `8.0 TB/s`（`+66.7%`），叠加 `4-bit` 权重访存减半，单步 Decode 权重读取耗时缩短 **`3.33×`**，将 `P99 TPOT` 轻松压入 **`4.5 ms`**（每秒生成 `220+ tokens/s`）。

---

## 三、 端到端跨代混搭架构图（Mermaid）

```mermaid
flowchart LR
    A["企业全场景 AI 流量 (500 QPS)"] --> B["存量风冷机房 (≤42kW/柜 · 零基建改造)<br/>HGX H200 (141GB FP8) Prefill + L2 DDR5 KV 池"]
    B -- "NIXL / Mooncake 400G RDMA<br/>异步传输压缩 KV Cache" --> C["新建/云端液冷高密区 (65–132kW/柜)<br/>B300 / MI355X (288GB NVFP4/MXFP4) Decode 池"]
    C --> D["单机 2.3TB HBM 常驻满血 671B/1T MoE<br/>P99 TPOT < 4.5ms · 成本降至 $0.014/1M (降 3.0×)"]
```

---

## 四、 跨代采购与机房规划 Checklist
- [ ] **拒绝在风冷周期内盲目全量报废 Hopper**：用跨代 PD 分离将 `H200` 转为專职 Prefill 与多模态视觉编码（Stage-E/P）节点，榨干全生命周期 5 年折旧价值。
- [ ] **精度门禁**：在 `B300 / MI355X` 上启用 `NVFP4 / MXFP4` 时，保持 Attention Query/Key 与 MoE Router 门控层为 `BF16/FP8` 混合精度，确保代码与数学推理零精度退化。
