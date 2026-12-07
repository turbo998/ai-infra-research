# 企业级大模型私有化持续后训练（Post-Training: SFT / DPO / GRPO RLVR）平台选型指南：训练引擎同步采样反模式 vs. veRL / OpenRLHF / slime 训推解耦容量与 TCO 精算

> **导读 / 适用读者**：本文面向规划**企业垂直领域大模型微调（SFT）、偏好对齐（DPO）以及面向代码/SQL/数学/合规规则的可验证奖励强化学习（GRPO RLVR）后训练平台**的 **Cloud & AI Solution Architect**。全文严格从**在训练 `FSDP (ZeRO-3)` 引擎内直接同步自回归生成反模式（`58.5%` 长尾推理空转气泡）vs. 主流开源后训练栈选型（`LLaMA-Factory` / `veRL` / `OpenRLHF` / `slime`）vs. 生产级 `16×H200 vLLM FP8 采样池 (G=8 前缀共享 + 异步截断续生) + 16×H200 FSDP2 训练池` 训推解耦架构**出发，彻底讲透：**为什么在 `GRPO` 强化学习中，75% 以上的时间都花在生成 $G=8$ 条长思维链（`16K` CoT Rollout）上，若采用同步等待最慢一条序列吐完再更新梯度的做法，会让整群 GPU 空转 `58.5%` 的时间（有效 MFU 仅 `22.4%`）并烧掉 `64× H200`（`$4.61M`）？如何通过“`veRL / slime` 内存级权重重分片（`1.2s` 切换为 `TP=4 vLLM FP8` 引擎，`G=8` 共享同一 Prompt KV 提速 `4.2×`）+ 训推异构池异步部分采样续生（Partial Rollout Continuation，空转气泡压至 `6.2%`）”，将有效 MFU 拉升至 `58.6%`，并将后训练集群从 `64× H200`（`$4.61M`）压降至 `32× H200`（`$2.30M`，立省 `$2.31M / -50.0%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise Post-Training & GRPO RLVR Platform Selection: Naive FSDP Rollout vs. veRL / OpenRLHF / slime Disaggregated vLLM Rollout Sizer](./enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#489`)**：[post-training-rlhf-grpo-verl-rollout-disaggregation-lab.html](../h5/post-training-rlhf-grpo-verl-rollout-disaggregation-lab.html)
> - **独立 HTML 计算器**：[enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer.html](../reports/enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-cards.html](../reports/enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-cards.html)

![Enterprise Post-Training GRPO RLVR Architecture Summary](../../assets/svg/enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（`70B` 领域推理模型持续 `GRPO RLVR` 后训练 · 每题采样 $G=8$ 条 · 最长 `16K` CoT） | ⛔ 反模式：训练 `FSDP` 原地同步生成 + 屏障死等最慢 `16K` 序列 | ☁️ 方案 A：离线 `SFT + DPO`（`LLaMA-Factory` 静态数据集） | ✅ 方案 B（推荐强化学习后训练）：`veRL / OpenRLHF / slime`（`16×H200 vLLM FP8 采样 + 16×H200 FSDP2 训练`） | 架构收益 / 选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **长尾思维链（Straggler）导致的集群空转气泡** | `58.5%`（90% 样本 2K 结束，全群干等 10% 的 16K 慢样本） | `<5%`（离线静态序列 Packing） | **`6.2%`（异步 Partial-Rollout：未吐完的长序列暂停并在下一 Step 继续生成）** | **消除 `-89.4%` 的长尾等待浪费** |
| **Rollout 自回归采样阶段速度** | `1.0×`（`FSDP ZeRO-3` 每吐 1 个词都要跨机 `All-Gather` 权重！） | N/A | **`4.2×`（`3D-HybridEngine` 重分片为 `TP=4 vLLM FP8` + $G=8$ 共享 Prompt Prefix KV）** | **采样吞吐翻 `4.2×`** |
| **全集群有效算力利用率（Effective MFU）** | `22.4%` | `54.0%` | **`58.6%`（无 Critic 模型 `GRPO` 省去 50% 显存 + 训推流水线重叠）** | **算力产出提升 `2.62×`** |
| **达到同等周迭代吞吐所需的 `H200` 卡数与 3 年 TCO** | `64× H200`（**`$4.61M`**） | `16× H200`（仅限简单格式微调） | **`32× H200`（`$2.30M`，甚至可 100% 跑在 `#859` 夜间潮汐借用卡上！）** | **3 年立省 `$2.31M`（`-50.0%`）** |

---

## 二、主流企业后训练（Post-Training）框架横向选型矩阵

| 评估维度 | **LLaMA-Factory / Unsloth** | **veRL (Volcano Engine RL / HybridEngine)** | **OpenRLHF (Ray + vLLM 分布式解耦)** | **slime (THUDM / SGLang 原生异步 RL)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心定位与算法覆盖** | **企业 `LoRA SFT / DPO / KTO` 零代码首选** | **大规模 `PPO / GRPO` 内存级权重重分片标杆** | **Ray 异步 Actor-Learner 物理分池最成熟** | **原生对接 `SGLang Radix` 与长尾异步 Partial Rollout** |
| **Rollout 推理加速引擎** | 离线无需在线采样 | 原生集成 `vLLM / SGLang`（`3D-HybridEngine` 同卡秒级切换） | 独立 `Ray vLLM Actor` 池经 NCCL 广播更新权重 | 深度集成 `SGLang FP8` 与 MoE `DeepEP` |
| **最佳适用场景** | **知识注入、客服话术微调、静态偏好对齐（≤16 卡）** | **32–512 卡高密度同步/半异步 `GRPO` 训练** | **训推跨节点物理分离、结合沙箱验证器（`#872`）** | **超长 `16K–64K` Agent 多步工具调用强化学习** |

---

## 三、生产落地 Checklist

- [ ] **演进路线铁律（先 `SFT/DPO` 后 `GRPO RLVR`）**：凡是缺乏确定性奖励验证器（如单元测试、SQL 执行器、正则/公式校验器）的主观文风任务，一律用 `LLaMA-Factory` 跑离线 `LoRA SFT + DPO`；只有具备可编程验证器的代码、问数、合规推理任务才上 `GRPO RLVR`；
- [ ] **严禁在 `FSDP ZeRO-3` 分片态直接跑 `model.generate()`**：必须使用 `veRL / OpenRLHF / slime` 将 Rollout 采样阶段切换至 **`vLLM / SGLang FP8`（开启 `--enable-prefix-caching` 让同一题目的 $G=8$ 次采样 100% 共享 Prompt KV）**；
- [ ] **开启异步 Partial Rollout 消除长尾气泡**：对超过平均长度 `2×` 仍未结束的 CoT 采样序列实行截断挂起、下一迭代续生，将 GPU 空转气泡压至 `<10%`。
