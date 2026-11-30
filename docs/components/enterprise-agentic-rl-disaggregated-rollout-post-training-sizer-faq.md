# 企业大模型强化学习后训练（`GRPO / RFT / DAPO`）训推分离架构（`veRL / slime / SkyRL`）、长尾生成气泡破局与沙箱验证池容量规划指南（#673）

> **Language / 语言**: **简体中文** | [English](./enterprise-agentic-rl-disaggregated-rollout-post-training-sizer-faq.en.md) · [📱 打开交互式 H5 精读页](../h5/agentic-rl-disaggregated-rollout-post-training-sizer-lab.html) · [🧮 打开交互式 Sizer](../reports/enterprise-agentic-rl-disaggregated-rollout-post-training-sizer.html) · [🃏 7-Card 评测报告](../reports/enterprise-agentic-rl-disaggregated-rollout-post-training-sizer-cards.html)
> **导航**: [返回总目录](../full-catalog-zh.md) · [L0–L9 全栈地图](../stack-map.md) · [可复现实验模型](../../experiments/enterprise_agentic_rl_disaggregated_rollout_post_training_sizer/README.md)

![架构总结图](../../assets/svg/enterprise-agentic-rl-disaggregated-rollout-post-training-faq-summary.svg)

---

## 1. 核心结论卡片（3 分钟速读）

1. **为什么企业做垂类深度推理（金融投研、Text-to-SQL、代码修复）的 `GRPO / RFT` 强化学习时，`64× H200` 集群的真实 GPU 利用率往往跌破 `25%`？**
   - 在强化学习后训练（Post-Training RL）中，每个训练 Step 分为三大阶段：**① 在线采样生成（`Rollout Generation`，占 `70%–85%` 耗时） → ② 确定性环境/沙箱奖励验证（`Reward / Sandbox Verification`） → ③ 策略梯度反向更新与权重同步（`Policy Update + Weight Sync`）**。
   - 若采用传统**同步混部（Option A: Sync Colocated `vLLM + FSDP`）**，当 `256` 个 Prompt 各采样 `G=8` 条轨迹（共 `2,048` 条）时，虽然中位数输出仅 `3,072 Tokens`（`~18s`），但 `P99` 疑难推理轨迹会拉长到 `24,576 Tokens`（`~165s`）。在全局同步屏障（Sync Barrier）下，提前跑完的 `60` 张 GPU 必须空转等待最后 `4` 张长尾轨迹卡，产生高达 **`61.4%` 的长尾木桶气泡（Straggler Bubble）**！再加上共享盘重加载权重（`42.0s/step`）与 CPU 沙箱验证排队（`38.5s/step`），集群有效吞吐仅 **`14,200 tok/s`（利用率 `22.2%`）**，跑完 `1,000` 步需 **`13.04 天`（`$64,329`）**。
2. **`veRL HybridEngine` 同卡零拷贝（Option B）与 `slime / SkyRL` 训推解耦异步流水线（Option D）的选型边界在哪里？**
   - **短思维链（`P99 L_out ≤ 4K`）选 Option B（同卡 `HybridEngine IPC`）**：通过同卡 CUDA IPC 将 `FSDP` 权重重分片至 `vLLM FP8` 的耗时从 `42.0s` 压至 **`1.60s`**，此时长尾气泡仅 `14.2%`，无需拆分集群。
   - **长思维链与多步工具调用 Agent（`P99 L_out = 8K–32K`）必选 Option D（训推物理分离 + 偏离度受限 `τ ≤ 2` + 截断前缀续写 `Prefix Continuation`）**：将 `64× H200` 按生产者-消费者黄金配比切分为 **`44× H200 Rollout 池（11 组 `TP=4 FP8 SGLang/vLLM`）+ 20× H200 Trainer 池（`FSDP2 + Sequence Parallel`）`**，当某条长轨迹在 Step $t$ 未跑完时，**暂停生成并通过 `400G RDMA NCCL Broadcast` 在 `1.45s` 内热更新权重，随后复用 Prefix KV Cache 继续生成剩余 Token（限定最大策略偏离步数 $\tau_{\max} \le 2$）**。长尾气泡从 `61.4%` 骤降至 **`6.8%`**，实测吞吐跃升 **`4.82 倍`（`68,400 tok/s` vs. `14,200 tok/s`，比同步 `HybridEngine` 快 `2.30 倍`）**，`Pass@1` 准确率达 **`72.4%`**，`1,000` 步周期从 `13.04 天` 缩至 **`2.71 天`（总成本 `$14,146`，立省 `-78.0%`）**！

---

## 2. 灵魂拷问 Q&A（架构师现场排雷）

### Q1：为什么完全不设限的纯异步分离（Option C: Unbounded Async Disaggregation）虽然吞吐高，却会导致模型训练崩盘？
- **解答**：如果允许 Rollout 池无限超前生成而不加策略版本（Policy Staleness $\tau$）限制，当某条 `24K` 慢轨迹或积压队列完成时，Trainer 池的策略权重 $\pi_{\theta_t}$ 已经向前更新了 $\tau = 8\sim 15$ 步。用落后 12 步的旧策略 $\pi_{\theta_{t-12}}$ 采样的轨迹计算 GRPO 优势函数会导致重要性采样比率 $\rho = \pi_{\theta_t} / \pi_{\theta_{t-\tau}}$ 方差爆炸、KL 散度失控，最终 `Pass@1` 从 `72.4%` 暴跌至 **`54.2%`（崩溃 `-18.2 pt`）**。
- **架构师铁律**：必须实施**有界异步（Bounded Staleness $\tau_{\max} \le 2$）+ 截断前缀续写（Partial-Trajectory Prefix Continuation）**：每当 Trainer 完成一步权重广播，仍在生成中的长轨迹立即切换到新权重并命中已有 Prefix KV 继续解码，既消灭了同步木桶等待，又保证轨迹新鲜度 $\tau \le 2$。

### Q2：如何手算 Rollout 池（$N_{\text{rollout}}$）与 Trainer 池（$N_{\text{train}}$）的最佳 GPU 配比，以及 CPU 验证沙箱（Verifier Sandbox）需要多少核？
- **解答**：
  1. **训推配比公式（Producer-Consumer Balance Law）**：
     $$\frac{N_{\text{rollout}}}{N_{\text{train}}} = \frac{R_{\text{train\_per\_gpu}}}{R_{\text{gen\_per\_gpu}}} \approx \frac{3,500\text{ tok/s/GPU (FSDP2 BF16)}}{1,580\text{ tok/s/GPU (FP8 Rollout)}} \approx 2.21 : 1$$
     在 `64× H200` 集群中，最优切分为 **`44 张 Rollout 卡（11× TP=4） : 20 张 Trainer 卡`**，双池流水线满载率高达 **`89.2%`**。
  2. **异步代码/SQL 沙箱验证池手算公式**：
     单步 `2,048` 条轨迹、每条单元测试/SQL 执行耗时 $t_{\text{sandbox}} = 1.8\text{ s}$。若在轨迹完成瞬间流式送入 **`384 vCPU` 容器沙箱池（每台 GPU 宿主机配 `48` 核轻量容器并发）**，验证完全被生成时间掩盖，Step 尾部阻塞仅 **`0.85s`**（硬件附加成本仅 `$840`，却省下 `$50,183` 的 GPU 空转费！）。

---

## 3. 四大 RL 后训练架构定量决策矩阵（`64× H200` · `70B GRPO G=8` · `1,000 Steps`）

| 评估维度 | Option A：同步混部 + 共享盘加载 | Option B：同卡 `HybridEngine IPC` (`veRL` 同步) | Option C：无界纯异步分离 (`48:16`, $\tau=12$) | Option D（SA 推荐）：有界异步分离 (`44:20`, $\tau \le 2$) + 前缀续写 + 异步沙箱 |
|---|---|---|---|---|
| **GPU 拓扑切分** | `64` 卡交替跑 Rollout 与 FSDP | `64` 卡同驻 `HybridEngine` 交替执行 | `48` Rollout + `16` Trainer（无界队列） | **`44` Rollout (`11×TP=4 FP8`) + `20` Trainer (`FSDP2`)** |
| **长尾生成气泡 (`P99=24K`)** | `61.4%`（严重空转） | `48.2%`（仍受同步屏障阻塞） | `9.5%` | **`6.8%`（立削 `-54.6 pt`）** |
| **70B 权重同步耗时** | `42.00 s`（Lustre/NFS 落盘） | `1.60 s`（同卡 CUDA IPC 重分片） | `1.85 s`（RDMA Broadcast） | **`1.45 s`（`400G RDMA NCCL Broadcast`，快 `29×`）** |
| **沙箱验证尾部阻塞** | `38.50 s`（`64 vCPU` 集中排队） | `14.20 s`（`128 vCPU` 批处理） | `2.10 s` | **`0.85 s`（`384 vCPU` 流式边生成边验）** |
| **单步总耗时 (`16M tok/step`)** | `1,126.8 s` | `536.9 s` | `248.1 s` | **`233.9 s`** |
| **系统有效吞吐 (`tok/s`)** | `14,200 tok/s` (`1.00×`) | `29,800 tok/s` (`2.10×`) | `64,500 tok/s` (`4.54×`) | **`68,400 tok/s` (`4.82×` 提速)** |
| **最终 `Pass@1` 评测准确率** | `71.8%` | `72.0%` | `54.2%`（严重失真崩盘！） | **`72.4%`（全方案最高）** |
| **`1,000` 步总周期 & 总成本** | `13.04 天` / **`$64,329`** | `6.21 天` / **`$30,924`** | `2.87 天` / `$14,752`（废片） | **`2.71 天` / `$14,146`（省 `-78.0%`）** |

---

## 4. 生产落地核对清单（Pre-Production Checklist）

- [ ] **禁止共享文件系统（NFS/Lustre）中转 RL 步间权重**：强制采用同卡 CUDA IPC（短 CoT）或跨机 `RDMA NCCL Broadcast`（长 CoT 训推分离），确保 `70B` 权重同步 `<2.0s`。
- [ ] **Rollout 池启用 `FP8 W8KV8` 与 `TP=4`（而非 `TP=8`）**：将 `44` 张 H200 拆成 `11` 个独立 `TP=4` 推理副本以最大化并发采样吞吐，并在 Trainer 侧保持 `BF16/FP32` 主权重与动态序列打包（Dynamic Sequence Packing，消除 Padding 浪费）。
- [ ] **配置策略偏离上限 $\tau_{\max} \le 2$ 与双裁剪重要性采样（Dual-Clipped IS）**：当回放池积压达到 $2\times$ Step 容量时对 Rollout 施加背压，并对跨步续写轨迹启用 Prefix KV 缓存续算。
- [ ] **按每张 Rollout GPU 配套 `6–8 vCPU` 隔离容器沙箱**：使用 `gVisor / Firecracker / rootless container` 池在单条轨迹输出 `<eos>` 的瞬间立即异步执行单元测试或 SQL 校验。
