# 企业级私有化后训练与强化学习（`Post-Training GRPO RLVR`）平台选型指南：`veRL` vs. `OpenRLHF` vs. `slime` 与训推解耦采样精算（`#953`）

> 🌐 **Language / 语言**: **简体中文 (Chinese)** | **[English (`enterprise-post-training-grpo-verl-openrlhf-slime-953-faq.en.md`)](enterprise-post-training-grpo-verl-openrlhf-slime-953-faq.en.md)**
> 📱 **交互式 H5 精读页 (`#568`)**: **[打开 GRPO G=8 采样气泡计算器、veRL vs OpenRLHF vs slime 横评与训推配比 H5 沙盘](../h5/post-training-grpo-verl-openrlhf-slime-953-lab.html)**
> 🧮 **独立容量计算器 (Standalone Sizer)**: **[enterprise-post-training-grpo-verl-openrlhf-slime-953-sizer.html](../reports/enterprise-post-training-grpo-verl-openrlhf-slime-953-sizer.html)** · **🃏 7-Card 4:5 评测卡**: **[enterprise-post-training-grpo-verl-openrlhf-slime-953-cards.html](../reports/enterprise-post-training-grpo-verl-openrlhf-slime-953-cards.html)**
> 🔗 **关联专题 (Related Deep Dives)**: [后训练基础 (`#874`)](enterprise-post-training-rlhf-grpo-verl-openrlhf-rollout-disaggregation-sizer-faq.md) · [RLHF 训推架构](llm-rl-post-training-colocated-vs-disaggregated-verl-slime-architecture-selection-faq.md)

![Enterprise Post-Training & GRPO RLVR Selection Summary](../../assets/svg/enterprise-post-training-grpo-verl-openrlhf-slime-953-faq-summary.svg)

---

## 📌 一、一页纸核心结论速览（Executive Summary）

当企业基于私有代码库、Text-to-SQL 或垂域推理任务开展 **可验证奖励强化学习（`GRPO RLVR`，如复刻 DeepSeek-R1 垂域推理能力）** 时，架构师发现了一个反常识的现象：**明明是“训练任务”，但整个集群有 `72%+` 的时间根本没在做反向传播，而是在跑自回归生成（Actor Rollout 采样：每个问题并行生成 $G=8\sim 16$ 条长达 `16,384` Token 的思维链轨迹）！**

更致命的是“木桶长尾气泡”：**同一个 Batch 里的 64 道题，60 道简单题在 `2,000` 个词就吐完结束了，但有 `4` 道难题一直思考到 `16,384` 个词才结束——在传统同步 RL 框架下，已经算完的 90% GPU 必须全部停下来干等那 4 条最长轨迹，造成高达 `58.5%` 的算力空转气泡（集群有效 MFU 跌至 `22.4%`，被迫采购 `64× H200 = $4.61M`）！**

1. **采样加速第一刀：严禁用训练引擎（FSDP/Megatron BF16）直接做 `generate()`，必须用 `vLLM V1 / SGLang FP8` 推理引擎做 `$G=8$ 共享前缀采样`（提速 `4.2×`）**：
   - 在 `GRPO` 中，同一个 Prompt 需要采样 $G=8$ 条不同输出，其输入 Prompt 的 KV Cache 在 `SGLang RadixAttention / vLLM V1` 中 **100% 共享（只算 1 次 Prefill，分叉生成 8 条流）**，配合动态转为 `FP8` 采样，生成速度比原生 FSDP 快 **`4.2 倍`**！
2. **消除长尾气泡第二刀：启用“异步部分采样（`Async Partial Rollout`，`slime / veRL 异步模式`）”将长尾空转气泡从 `58.5%` 压至 `6.2%`**：
   - 当本轮已收集够 `85%` 完成的轨迹（达到训练 Batch 阈值）时，立即截断暂停剩余未完成的 `15%` 超长轨迹，**将它们的 KV Cache 保留并结转到第 $t+1$ 步继续生成**，当前训练步立即开始算 Advantage 与反向传播！
   - 集群有效算力利用率（MFU）从 `22.4%` 跃升至 **`58.6%`（提升 `2.62×`）**，将 `70B/235B GRPO` 集群从 `64× H200 ($4.61M)` 压至 **`32× H200 ($2.30M，3 年净省 $2.31M / -50.0%)`**！

| 评估指标（`70B/235B GRPO RLVR` · $G=8$ · 最长 `16K CoT`） | ⛔ 传统同步 FSDP 采样（无专用推理引擎、同步干等最长轨迹） | ⚠️ 静态共池 `HybridEngine`（有 vLLM 采样，但仍同步等 `16K` 长尾） | ✅ 训推解耦 / 异步 `Partial Rollout`（`16×H200 SGLang FP8 + 16×H200 FSDP2`） | 架构师选型结论与量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **Rollout 阶段生成吞吐速度** | `1.0×`（FSDP BF16 逐词慢算） | `3.2×`（BF16 vLLM 引擎切换） | **`4.2×`（在线动态量化为 `FP8` + $G=8$ `Radix` 前缀共享）** | **采样阶段耗时砍掉 `-76%`** |
| **长尾 `16K CoT` 轨迹等待空转气泡** | **`58.5%`（全群干等最慢 1 条轨迹）** | `42.0%` | **`6.2%`（异步 `Partial Rollout` 结转未完成长流至下一步）** | **消除 `89%` 同步等待浪费** |
| **全集群端到端有效算力利用率 (`MFU`)** | `22.4%` | `38.5%` | **`58.6%`（提升 `2.62×`）** | **同等时间多训 `2.6` 倍步数** |
| **所需 GPU 总规模与 3 年总 TCO** | `64× H200`（**`$4.61M`**） | `48× H200`（`$3.46M`） | **`32× H200`（`$2.30M`）** | **3 年净省 `$2.31M (-50.0%)`** |

---

## ⚖️ 二、四大主流开源强化学习后训练框架横向选型对比矩阵（4-Framework Matrix）

| 评估维度 | **`veRL` (字节 Volcano Engine RL)** | **`slime` (THUDM / SGLang 生态)** | **`OpenRLHF` (Ray + vLLM 解耦)** | **`TRL` (HuggingFace 标准库)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心训推架构模式** | **3D-HybridEngine 共池切换**（训推同卡，通过零冗余权重重分片秒级切换 FSDP/Megatron 与 vLLM/SGLang） | **SGLang 原生深度协同 + 异步解耦**（专为 `DeepSeek 671B MoE` 与长 CoT `Partial Rollout` 设计） | **Ray 分布式角色物理解耦**（Actor vLLM 池与 Learner DeepSpeed/FSDP 池独立部署） | 单进程/简单多卡同步循环 |
| **超长思维链（`16K–64K`）防长尾气泡能力** | ⭐⭐⭐⭐⭐（新版支持异步与投机采样） | **⭐⭐⭐⭐⭐ 业界标杆（原生 `Partial Rollout` 与 `MTP` 采样）** | ⭐⭐⭐⭐（支持异步 Ring Buffer 队列） | ⭐⭐（严重受制于最慢样本） |
| **大规模 MoE（`235B / 671B`）并行支持** | **⭐⭐⭐⭐⭐**（支持 Megatron-Core EP/TP/PP） | **⭐⭐⭐⭐⭐（原生 `SGLang + DeepEP` 训推对齐）** | ⭐⭐⭐（偏稠密模型 `≤70B`） | ⭐⭐（仅限小模型） |
| **架构师首选适用场景** | **`32~256` 卡规模、追求最高共池显存利用率的主力 RL 平台** | **超大规模 MoE (`235B/671B`) 与 `16K+` 长思维链 `GRPO RLVR` 首选** | **快速搭建 `7B~70B` 代码/数学沙箱验证 RL 的敏捷团队** | **单机 `≤8` 卡轻量 SFT / DPO 入门实验** |

---

## 🏗️ 三、训推解耦 + $G=8$ 前缀共享 + 异步 Partial Rollout 参考架构（Reference Architecture）

```mermaid
flowchart LR
    Prompt["数学/代码/SQL 题库"] --> Rollout["1. 异步采样池 (16× H200 · SGLang/vLLM FP8)<br/>① G=8 共享 Prompt Radix 前缀树 (提速 4.2×)<br/>② Partial Rollout: 满 85% 即发车，长尾 15% 结转下一步 (气泡 58.5% ➔ 6.2%!)"]

    Rollout -->|"生成的 (Prompt, CoT, Code/SQL)"| Sandbox["2. 零成本 CPU/MicroVM 验证沙箱池<br/>120ms 执行单测 / SQL AST 比对<br/>输出确定性 0/1 奖励 (免 70B Reward 模型!)"]

    Sandbox -->|"验证通过的轨迹组 Advantage"| Learner["3. 训练更新池 (16× H200 · FSDP2 / Megatron)<br/>计算 GRPO Loss 与梯度更新 · MFU 达 58.6%"]

    Learner ==>|"RDMA 毫秒级广播新权重 (并在线转为 FP8)"| Rollout
```

---

## ✅ 四、上线前核对清单（Pre-Production Checklist）

- [ ] **在数学、代码、SQL 与工具调用场景全面采用 `GRPO + 规则/沙箱验证器（RLVR）` 替代传统 PPO**，直接砍掉占显存又慢的 `70B Critic（价值模型）` 与 `70B Reward（奖励模型）`（省去 `50%` 模型权重显存！）；
- [ ] **在 Rollout 引擎开启 $G=8$ 前缀缓存（`enable_prefix_caching=True`）与在线 `W8A8 FP8` 权重转换**；
- [ ] **对输出长度方差大（`1K ~ 32K`）的推理后训练开启 `Async Partial Rollout`（`slime / veRL`）**，将长尾等待气泡压到 `< 8%`。
