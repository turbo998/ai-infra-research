# 企业级高密智算机房液冷（`Air vs. RDHx vs. 冷板式液冷 DLC`）与 400G/800G 互连介质（`DAC 铜缆 vs. LPO vs. DSP 光模块`）选型及 PUE 精算指南（`#958`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-faq.en.md`)](enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#573`)**: **[打开机柜功率密度与 PUE 1.42➔1.12 电费计算器、冷板液冷 DLC 零降频与 DAC/LPO/DSP 光互连选型沙盘](../h5/ai-datacenter-dlc-cooling-lpo-optics-pue-958-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-sizer.html](../reports/enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-cards.html](../reports/enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [智算网络 Scale-Up vs Scale-Out (`#933`)](enterprise-ai-network-scaleup-scaleout-rocev2-busbw-933-faq.md) · [旗舰 GPU 云主机选型 (`#948`)](enterprise-azure-nd-gb200-h200-aws-p5e-maas-ptu-tco-948-faq.md)

![Enterprise AI Datacenter Liquid Cooling & LPO Optics Summary](../../assets/svg/enterprise-ai-datacenter-dlc-cooling-lpo-optics-pue-958-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

当企业自建或托管 **`64` 台 8 卡 `H200/B200`（单机功耗 `10.2–14.5 kW`）或 `GB200 NVL72`（单柜功耗 `120–132 kW`）** 集群时，最容易被纯软件架构师忽视、却在投产后造成百万美元损失的是 **“风冷热降频（Thermal Throttling）”与“高热 DSP 光模块闪断（Link Flap）”** 两大物理杀手：
1. **传统精密空调风冷在 `40–45 kW/柜` 撞上物理死墙，高温降频直接蒸发 `12.5%` 有效算力**：
   - 在传统风冷机房（`PUE = 1.42`）中，仅服务器暴力风扇就要吃掉整机 `18%~22%` 的额外功率；当 GPU 核心温度突破 **`82°C`**、HBM3e 温度突破 **`85°C`** 时，硬件保护机制会强制将 Tensor Core 频率下调 **`12.5%~18.5%`**——相当于 `512` 张 H200 里有 **`64` 张卡（价值 `$3.64M`）白白蒸发**！
2. **全网盲目采购 `16W` 传统 `800G DSP 光模块`，导致高温闪断毁掉同步集合通信**：
   - 每个 `800G DR8/FR4 DSP` 光模块内置高功耗数字信号处理芯片（单只功耗 `15~16W`），当外壳温度超过 **`70°C`** 时误码率（BER）陡增并触发秒级链路闪断（Link Flap），在百卡同步训练或 MoE `All-to-All` 中引起全群停顿！

**三大黄金选型与定容铁律（3 年综合净省 `$4.82M`）**：
1. **制冷分界线铁律：`< 35 kW/柜` 用热通道封闭风冷，`35–55 kW/柜` 用背门热交换器（`RDHx`），`> 45–50 kW/柜`（H200 高密柜及全部 Blackwell B200/GB200）强制采用“冷板式液冷（`Direct-to-Chip Cold-Plate DLC` + `N+1 CDU`）”**：
   - 冷板液冷直接带走 `75%~85%` 的芯片热量，将机房 `PUE` 从 `1.42` 压至 **`1.12`（省下 `$0.68M` 电费）**，且把 GPU 核心温度死死按在 **`56~60°C`（`0.0%` 热降频，仅需 `448× H200` 即可跑出风冷 `512× H200` 的有效算力，直接少买 `64` 张卡省 `$3.64M`！）**。
2. **400G/800G 互连介质距离分级法则（砍掉 `48%` 光模块功耗与 `65%` 闪断率，再省 `$0.50M`）**：
   - **`≤ 3m ~ 5m`（同机柜 GPU 到柜顶 ToR Leaf 交换机）**：**100% 强制使用 `DAC 无源铜缆` 或 `ACC 有源铜缆`**（功耗 `< 0.1W`，单价仅为光模块的 `1/8`，**零光模块激光器热老化闪断**！）；
   - **`5m ~ 100m`（同机房相邻机柜 Leaf 到 Spine 交换机）**：**优先采用 `LPO（Linear Pluggable Optics，线性直驱光模块）`**——砍掉高发热 DSP 芯片，单模块功耗从 `16W` 降至 **`8.5W (-47%)`**、外壳降温 `15°C`、转发延迟降低 `120 ns`，闪断故障率下降 **`65%`**；
   - **`> 100m ~ 2km`（跨模组/跨楼层远距）**：才使用传统全功能 `DSP 光模块`。

| 评估指标（等效 `448× H200` 满血算力需求 · 3 年周期） | ⛔ 传统风冷机房 (`PUE 1.42`) + 全网 `800G DSP` 光模块 | ⚠️ 背门液冷 `RDHx` (`PUE 1.24`) + 混合光模块 | ✅ 冷板式液冷 `DLC` (`PUE 1.12`) + 柜内 `DAC` + 跨柜 `LPO` | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **单机柜可承载功率密度与芯片结温** | `≤ 20 kW/柜`（核心 `>82°C`，风扇满转噪音 `>92dB`） | `35–55 kW/柜`（核心 `72°C`） | **`80–132 kW/柜`（核心稳压 `58°C`，单柜可装 `32~72` 卡！）** | **缩短机柜间线缆距离，使铜缆/LPO 成为可能** |
| **热降频与光闪断造成的算力折损（需采购卡数）** | **折损 `12.5%`（被迫采购 `512× H200 = $29.08M`）** | 折损 `3.5%`（需 `464× H200`） | **`0.0%` 降频 + 闪断降 `65%`（仅需 `448× H200 = $25.44M`）** | **少买 `64` 张卡，直接省下 `-$3.64M`** |
| **3 年机房总电费与光模块采购成本** | `$4.62M` 电费 + `$1.60M` DSP 光模块 = `$6.22M` | `$4.03M` + `$1.25M` = `$5.28M` | **`$3.64M` 电费 + `$0.90M` (`DAC+LPO`) = `$4.54M` (含液冷改造后净省 `$1.18M`)** | **PUE 降至 `1.12`，光模块省电 `48%`** |
| **3 年综合总拥有成本 (`Compute + Facility + Optics`)** | **`$38.94M`** | `$35.80M` | **`$34.12M`** | **3 年综合净省 `-$4.82M (-12.4%)`** |

---

## 🏗️ 二、`80–132 kW` 冷板液冷机柜（`CDU N+1`）与 `DAC + LPO` 分级互连参考架构（Reference Architecture）

```mermaid
flowchart TB
    Facility["机房一次侧冷冻水环路 (28°C–32°C 高温进水 · 全年自然冷却 Free Cooling)"] --> CDU["1. 机柜列级液冷分配单元 (Row CDU N+1 冗余)<br/>二次侧去离子水/丙二醇液环路 · 压差自动调节 · 漏液绳秒级告警"]

    CDU --> Rack["2. 80–132 kW 高密液冷算力柜 (单柜 4~8 台 8×H200/B200 或 GB200 NVL72)<br/>① 冷板 (Cold Plate) 覆盖 GPU + CPU + NVSwitch，带走 82% 热量 (核心稳压 58°C)<br/>② 盲插快拧无滴漏接头 ( Dripless Quick-Disconnect ) + 节点独立接水盘"]

    Rack -->|"柜内 ≤3m: 100% 无源/有源铜缆 DAC/ACC<br/>0.1W 功耗 · 零激光器热闪断!"| Leaf["3. 柜顶液冷 ToR Leaf 交换机 (64× 800G)"]

    Leaf -->|"同列跨柜 ≤50m: 800G LPO 线性直驱光模块<br/>8.5W 功耗 (-48%) · 少 120ns 延迟 · 闪断率降 65%"| Spine["4. 智算网络 Spine 交换机矩阵"]
```

---

## ✅ 三、上线前核对清单（Pre-Production Checklist）

- [ ] **单机柜功率一旦超过 `45 kW`（每柜装 `≥ 4` 台 8 卡 H200/B200），立项阶段直接锁定冷板式液冷（`Direct-to-Chip DLC`）**，严禁听信机房物业“多加几台精密空调就能吹透”的承诺；
- [ ] **通过高密液冷把原本分散在 32 个风冷机柜的节点浓缩进 `8` 个高密液冷机柜**——这不仅省机柜租金，更把 GPU 到 Leaf 的距离全部缩短到 `≤ 3m`（全换 `DAC` 铜缆），把 Leaf 到 Spine 的距离缩短到 `≤ 30m`（全换 `LPO` 光模块）！
- [ ] **强制配置液冷三道防漏安全门禁**：`盲插防滴漏快换接头（盲插验证）+ 每层服务器底部导流槽与光电漏液传感器 + CDU 负压/恒压巡检`。
