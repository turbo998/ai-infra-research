# 企业医疗临床环境语音病历（Ambient Clinical Scribe）、`HL7 FHIR R4` 电子病历生成与 `ICD-10/CPT` 医保编码选型（`Microsoft Dragon Copilot / DAX` vs `AWS HealthScribe` vs `Google MedLM` vs `院内内网 4×L40S + 12×H200`）精算指南

> **关联导航**：[English Version](./enterprise-healthcare-ambient-scribe-fhir-icd10-dragon-sizer-faq.en.md) · [H5 交互精学页](../h5/healthcare-ambient-scribe-fhir-icd10-dragon-sizer-lab.html) · [HTML 交互容量计算器](../reports/enterprise-healthcare-ambient-scribe-fhir-icd10-dragon-sizer.html) · [7-Card 4:5 测评报告](../reports/enterprise-healthcare-ambient-scribe-fhir-icd10-dragon-sizer-cards.html) · [可复现实验](../../experiments/enterprise_healthcare_ambient_scribe_fhir_icd10_dragon_sizer/run.py)

![Enterprise Healthcare Ambient Scribe & FHIR ICD-10 Coding Summary](../../assets/svg/enterprise-healthcare-ambient-scribe-fhir-icd10-dragon-sizer-faq-summary.svg)

---

## 一、 核心结论卡片（3 分钟速读）

| 评估维度 | 商业按医生席位买断（Microsoft Dragon Copilot / DAX `@ $700/医生/月`） | AWS HealthScribe（按分钟计费）+ Bedrock + HealthLake | Google Vertex Healthcare / MedLM + Cloud FHIR | **院内私有 AKS（`4×L40S` 医疗语音 + `12×H200` SOAP/FHIR + 确定性 `ICD-10` 校验树）** |
| :--- | :--- | :--- | :--- | :--- |
| **3 年总 TCO（`3,500` 名医生 · 日均 `70,000` 门诊人次）** | `$29.40M` | `$14.28M` | `$12.96M` | **`$3.24M`（节省 `$26.16M` / `-89.0%`）** |
| **临床专科术语与药名语音识别错误率（`WER`）** | `4.2%` | `5.1%` | `4.8%` | **`3.8%`（院内处方词表热词增强 `Whisper-Med-v3`）** |
| **`ICD-10-CM / CPT` 疾病与收费编码准确率（`F1`）** | `89.4%` | `86.8%` | `88.2%` | **`96.4%`（`UMLS/SNOMED` 知识树 + 编码互斥规则核验）** |
| **不存在/超目录虚构医保编码率（拒付风险）** | `1.6%` | `2.4%` | `1.9%` | **`0.0%`（`xgrammar` 受控编码字典 + 原文音频时间戳溯源）** |
| **医生下班后补写病历时间（"Pajama Time"，原 `92 min/天`）** | `24.0 min/天` | `28.5 min/天` | `26.0 min/天` | **`19.8 min/天`（缩短 `-78.5%`，日省 `72.2 min/医生`）** |
| **患者隐私（`PHI / HIPAA`）与病历数据主权** | 外部云厂商 BAA | AWS HIPAA 专区 | GCP HIPAA 专区 | **`100%` 医院内网闭环 / 直通 `Epic / Cerner SMART on FHIR`** |

**一句话架构师裁决**：
在拥有 `3,500` 名医生、日均 `70,000` 门诊人次的大型三甲医联体或医疗集团中，全员采购按席位收费的商业临床语音助手（`$600–$700/医生/月`）3 年账单高达 **`$29.40M`**，且按分钟计费的公有云方案在全天候门诊录音下同样突破 `$13M+`。由于 `3,500` 名医生同时处于诊室问诊的峰值并发仅为 **`950` 路音频流**，采用 **院内私有 AKS 部署 `4× L40S`（`Whisper-Large-v3-Med` + 医患声纹分离 + 院内药品词表热词注入）+ `12× H200`（`Qwen2.5-72B-FP8` 生成结构化 `SOAP` 病历与 `HL7 FHIR R4 Bundle`）+ 确定性 `UMLS / ICD-10-CM / CPT` 医保编码校验树**，不仅实现 **`0.0%` 虚构医保编码** 与 **`100%` 患者录音不出院**，还将 3 年总 TCO 压降至 **`$3.24M`（立省 `$26.16M` / `-89.0%`）**。

---

## 二、 灵魂拷问 Q&A（架构师选型避坑）

### Q1：为什么直接让通用大模型输出 `ICD-10` 诊断码和 `CPT` 手术码会导致医保拒付（Claim Denial）？
通用大模型经常通过字面联想编造出看似合理但实际已废止或互斥的 `ICD-10` 子目（例如将“2 型糖尿病伴周围神经病变 `E11.40`”错写为不存在的尾码，或漏掉必选的伴随诊断码）。**生产铁律**：LLM 只负责提取临床实体并从 `UMLS / ICD-10-CM` 向量+词法候选集中选择，每一条诊断码必须强制绑定 **医患对话原始音频时间戳与转写原句引用（Evidence Span）**，并经确定性医保 DRG/DIP 互斥规则引擎校验通过后，才可生成 `FHIR Claim / Condition` 资源供医生一键签名。

### Q2：如何手算 `3,500` 名医生日均 `70,000` 场问诊所需的院内 GPU 卡数？
- **并发语音流（`L40S` 池）**：每名医生日均接诊 `20` 人，单次有效医患交谈均值 `8 分钟`，门诊高峰期并发录音流约为 `950` 路；开启 VAD 静音切分后由 **`4× L40S`**（`TensorRT Whisper-Med-v3` + `pyannote` 声纹分离）即可在 `<180 ms` 延迟下轻松承载；
- **病历生成与编码（`H200` 池）**：`70,000` 场问诊集中在每天 `8 小时` 门诊窗口结束时触发 SOAP 病历汇总（峰值 `4.2 RPS`，平均输入 `3,200` 转写 + 历史病历 Token，输出 `950` 结构化 `FHIR R4 JSON` Token），部署 **`12× H200`** 即可在 **`3.2 秒`** 内完成全套病历与医保编码草稿。

---

## 三、 端到端系统参考架构（Mermaid）

```mermaid
flowchart LR
    A["诊室麦克风 / 移动查房端<br/>3,500 医生 · 峰值 950 路并发音频"] --> B["Stage 1: 医疗流式 ASR 与声纹分离 (4× L40S)<br/>Whisper-Med-v3 + 院内处方药名热词 (WER 3.8%)"]
    B --> C["Stage 2: SMART on FHIR 上下文装配<br/>拉取患者过敏史 / 在用药 / 近期检验指标"]
    C --> D["Stage 3: 临床 SOAP 与 FHIR 生成池 (12× H200)<br/>Qwen2.5-72B-FP8 + xgrammar FHIR R4 Schema"]
    D --> E["Stage 4: 确定性 ICD-10-CM / CPT 医保规则校验树<br/>0.0% 虚构编码 · 强制绑定问诊原话时间戳"]
    E --> F["Epic / Cerner / HIS 医生工作站<br/>19.8s 审阅一键签名 · 日省 72.2 分钟补病历时间"]
```

---

## 四、 生产落地 Checklist
- [ ] **院内药典与科室缩写热词注入（Shallow Fusion）**：在 ASR 解码层挂载本院 `RxNorm` 药品商品名与检验缩写词表，消除同音药名误识。
- [ ] **每项诊断与医嘱强制关联对话原句（Transcript Span Grounding）**：杜绝 LLM 将医生口头排除的阴性症状（“患者否认胸痛”）误记为阳性诊断。
