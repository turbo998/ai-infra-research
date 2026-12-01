# 【Milestone #725】企业智能制造产线光学质检（`11.5ms Edge AOI`）、预测性维护（`PdM`）与 `IEC 62443` 隔离设备维修助手选型（`Siemens Industrial Copilot / AWS Monitron` vs `公有云视觉 API` vs `产线边缘 Jetson 11.5ms + 4×L40S 振动 RUL + 8×H200 内网 SOP Agent`）精算指南

> **关联导航**：[English Version](./enterprise-milestone-725-manufacturing-aoi-pdm-plc-sop-sizer-faq.en.md) · [H5 交互精学页](../h5/milestone-725-manufacturing-aoi-pdm-plc-sop-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-milestone-725-manufacturing-aoi-pdm-plc-sop-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-milestone-725-manufacturing-aoi-pdm-plc-sop-sizer-cards.html) · [可复现实验](../../experiments/enterprise_milestone_725_manufacturing_aoi_pdm_plc_sop_sizer/run.py)

![Enterprise Manufacturing Edge AOI, PdM & PLC SOP Summary](../../assets/svg/enterprise-milestone-725-manufacturing-aoi-pdm-plc-sop-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | 商业工业套件 + 云端预测维护（`Siemens Industrial Copilot / AWS Monitron`） | 公有云视觉 API + 旗舰 LLM 远程排障（违规反模式） | **三级制造智算底座（工位 `Jetson 11.5ms AOI` + 厂区 `4×L40S` 振动 `RUL` + `8×H200` `IEC 62443` 维修 SOP Agent）** |
| :--- | :--- | :--- | :--- |
| **3 年总 TCO（`80` 条高速 SMT/锂电/机加产线）** | `$7.20M` | `$5.64M`（漏检停线损失巨大） | **`$1.66M`（节省 `$5.54M` / `-76.9%`）** |
| **高速流水线在线光学质检延迟（`P99`，节拍红线 `<15 ms`）** | `14.0 ms` | `285.0 ms`（来不及气吹剔除） | **`11.5 ms`（工位边缘 `TensorRT-FP8` 硬实时）** |
| **微米级虚焊/极片毛刺漏检逃逸率（Defect Escape）** | `0.12%` | `0.45%` | **`0.02%`（边缘初筛 + 厂区 `L40S` 2.5% 疑似件二次复判）** |
| **主轴/冲压机非计划停机时间削减（Unplanned Downtime）** | `-28.0%` | `-16.5%` | **`-46.5%`（`4×L40S` 高频振动 FFT + 剩余寿命 `RUL` 预测）** |
| **设备故障机修平均修复时间（`MTTR`，原人工 `110 min`）** | `42.0 min` | `54.0 min` | **`18.0 min`（缩短 `-83.6%`，PLC 报警码直查维修图纸与备件）** |
| **`IEC 62443` 工控安全分区分域与工艺配方主权** | 云网关连接 | 违反 OT 内网隔离 | **`100%` `IEC 62443 Level-3 DMZ` 车间内网闭环** |

**一句话架构师裁决**：
在每分钟产出 `60` 件产品（单件气吹剔除窗口 `<15 ms`）、每小时非计划停线损失高达 `$45,000` 的电子 SMT、动力电池与精密机加车间中，**绝对禁止把工业相机高清原图传到公有云做实时质检（`285 ms` 跨网延迟会导致瑕疵品早已流向下道工序），也绝对禁止让大模型直接向 PLC 写入寄存器控制字**。最佳生产架构是 **“工位边缘硬实时（Level 1/2）+ 厂区私有智算（Level 3 DMZ）三级协同”**：
1. **工位边缘层（`Jetson Orin` Industrial）**：以 **`11.5 ms P99`** 执行 `TensorRT-FP8` 视觉检测驱动 PLC 气阀剔除，仅将 `2.5%` 边界疑似瑕疵切片异步传至厂区机房；
2. **厂区预测性维护与复判层（`4× L40S`）**：对疑似缺陷做二次高精度复判（漏检率压至 **`0.02%`**），同时聚合全厂主轴/轴承高频振动频谱（`FFT`）预测剩余寿命（`RUL`），提前在计划换型窗口更换轴承（非计划停机减少 **`-46.5%`**）；
3. **机修排障与挂牌上锁（`LOTO`）SOP 助手（`8× H200`）**：根据西门子/发那科 PLC 报错码秒级检索 3,000 份设备电路图、历史维修单与 ERP 备件库位，强制置顶安全断电挂牌（`LOTO`）步骤，将机修 `MTTR` 从 `110 分钟` 压缩至 **`18 分钟`（`-83.6%`）**，3 年净省 **`$5.54M`（`-76.9%`）**。

---

## 二、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["80 条高速产线工业相机 (60件/分)<br/>硬节拍预算 < 15ms"] --> B["Level 1/2 工位边缘: Jetson Orin<br/>11.5ms TensorRT-FP8 实时剔除"]
    B -- "2.5% 边界疑似图 + 轴承高频振动流" --> C["Level 3 厂区机房: 4× L40S<br/>VLM 复判 (0.02% 漏检) + FFT 剩余寿命 RUL (-46.5% 停机)"]
    D["PLC 报警码 / CNC 故障停机"] --> E["Level 3 厂区机房: 8× H200 维修 SOP Agent<br/>检索电气图纸 + 备件库位 + 强制 LOTO 安全锁 (MTTR 110m→18m)"]
```

---

## 三、 生产落地 Checklist
- [ ] **工位质检严守 `<15 ms` 本地闭环**：断网状态下产线边缘盒子必须 `100%` 独立维持正常分拣节拍。
- [ ] **维修 SOP 输出强制置顶 `LOTO`（Lockout/Tagout 挂牌上锁）高压断电确认**：防止新手机修工带电开柜触电或机械夹伤。
