# 企业级多租户微调与百 LoRA 并发推理（Multi-LoRA Serving）选型指南：云端专属微调实例 vs. 自建 vLLM V1 + S-LoRA 动态热加载池显存、延迟与 TCO 精算

> **导读 / 适用读者**：本文面向规划**集团多子公司垂直领域专属大模型、SaaS 行业客户定制微调（法律/医疗/财务/电商话术 LoRA）与多任务 Agent 专精插件平台**的 **Cloud & AI Solution Architect**。全文严格从**微调权重合并反模式（`Merge LoRA into Base` 独立部署）vs. 云端专属微调托管端点（`Azure Fine-Tuned PTU` / `AWS Bedrock Custom Model`）vs. 自建 `vLLM V1 + S-LoRA Unified Paging + BGMV` 共享底座动态热加载池**出发，彻底讲透：**为什么把 `120` 个业务部门各自的 `180 MB` LoRA 合并进 `70B` 底座并独立部署（即便每分钟仅 `24` 个活跃租户，每个 `70B` 副本占 `4× H200`），会白白复制 `24` 份 `70 GB` 底座权重并烧掉 `96× H200`（`$6.91M`）？如何通过“`6` 组共享 `4× H200` 底座（共 `24× H200`）+ `S-LoRA` 统一分页显存池（HBM 常驻 `32` 个热 LoRA 共 `5.76 GB`，主机 DDR5 存放全部 `120` 个 LoRA 共 `21.6 GB`，PCIe Gen5 `2.4ms` 零停顿热切换）”，将总卡数从 `96` 张压降至 `24` 张（立省 `72× H200` / `$5.18M` / `-75.0%`）？**
> - **英文伴侣版本 (English Companion)**：[Enterprise Multi-Tenant Fine-Tuning & Multi-LoRA Serving Selection: Dedicated Deployments vs. Shared vLLM V1 + S-LoRA BGMV Pool Sizer](./enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer-faq.en.md)
> - **交互式 H5 学习页 (`#477`)**：[multi-lora-serving-cloud-vs-vllm-slora-bgmv-pool-lab.html](../h5/multi-lora-serving-cloud-vs-vllm-slora-bgmv-pool-lab.html)
> - **独立 HTML 计算器**：[enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer.html](../reports/enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer.html)
> - **7-Card 4:5 视觉报告**：[enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer-cards.html](../reports/enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer-cards.html)

![Enterprise Multi-LoRA Serving Architecture Summary](../../assets/svg/enterprise-multi-lora-serving-cloud-dedicated-vs-vllm-slora-bgmv-pool-sizer-faq-summary.svg)

---

## 一、Executive Summary：3 分钟看懂核心结论

| 核心决策指标（`120个` 业务微调 LoRA · 每分钟 `24个` 活跃 · 总吞吐 `400 QPS` · `70B FP8` 底座） | ⛔ 反模式：每个微调模型 Merge 进底座独立部署（`W = W_base + BA`） | ☁️ 方案 A：云端托管微调模型（`Azure Fine-Tuned / Bedrock Multi-Adapter`） | ✅ 方案 B（推荐 ≥`5` 个活跃微调租户）：`vLLM V1 + S-LoRA + BGMV` 共享底座池 | 架构收益 / 选型依据 |
| :--- | :--- | :--- | :--- | :--- |
| **全集群底座权重总显存开销** | `24 副本 × 70 GB = 1,680 GB`（底座重复加载 24 次） | 云端托管（按部署实例/小时或 PTU 计费） | **`6 副本 × 70 GB = 420 GB` + `32×180MB` 热 LoRA** | **权重显存节省 `-73.0%`** |
| **冷门租户 LoRA 首次请求切换延迟** | `18,000 ms`（从磁盘/对象存储拉取完整 `70 GB` 权重） | `300 ms–2,000 ms` | **`2.4 ms`（从主机 Pinned DDR5 经 PCIe Gen5 异步预取 `180 MB`）** | **热切换提速 `7,500×`** |
| **跨租户混合 Continuous Batching 效率** | `0%`（不同合并模型无法合批，长尾实例利用率 `21.5%`） | 支持同底座多 Adapter 路由 | **`91.5%`（`Y = XW_base + X(A_i B_i)` 共享底座矩阵乘）** | **彻底消除长尾租户空转** |
| **所需 GPU 总规模（`H200`）** | `24 × 4 = 96× H200` | 免运维（适合 `<10` 个低频 LoRA） | **`6 × 4 = 24× H200`** | **缩减 `72× H200`（`-75.0%`）** |
| **3 年总拥有成本（GPU TCO）** | **`$6.91M`** | `$2.80M–$7.50M` | **`$1.73M`** | **3 年立省 `$5.18M`（`-75.0%`）** |

---

## 二、为什么微调后绝对不能习惯性执行 `merge_and_unload()` 导出完整大图去上线？

```mermaid
flowchart LR
    subgraph Bad["⛔ 反模式：训练后 merge_and_unload() 导出 120 个 70GB 独立模型 (96× H200 = $6.91M)"]
        B1["120 个部门各自微调 180MB LoRA<br/>合并进 70GB 底座生成 120 个完整模型"] --> B2["无法跨租户合批 (Batching)<br/>24 个活跃租户各自独占 4× H200"]
        B2 --> B3["长尾租户 80% 时间空转<br/>冷加载耗时 18 秒 · 烧掉 96× H200"]
    end
    subgraph Good["✅ 生产范式：保持 LoRA 独立 + vLLM S-LoRA 共享底座池 (24× H200 = $1.73M)"]
        G1["网关按 lora_id 一致性哈希路由<br/>120 个 180MB LoRA 常驻主机 DDR5 (21.6GB)"] --> G2["HBM 常驻 1 份 70GB 底座 + 32 个热 LoRA<br/>冷 LoRA 经 PCIe 2.4ms 零停顿换入"]
        G2 --> G3["24 个租户请求合批共跑 1 次 XW_base<br/>叠加 BGMV 增量 · 仅需 24× H200 (省 $5.18M)"]
    end
```

### 灵魂拷问 1：不合并 LoRA（运行时多算一次 $X A_i B_i$）会不会拖慢推理延迟？什么时候才应该合并（Merge）？
- **工程真相（`r=32` 仅增加 `<6%` 访存，却换来 `4×` 合批吞吐）**：
  1. 在 Decode 阶段，推理瓶颈在于从 HBM 读取 `70 GB` 的底座权重 $W_{\text{base}}$。若 24 个不同租户的请求各自跑独立合并模型，GPU 必须读取 $24 \times 70\text{ GB} = 1,680\text{ GB}$ 权重；
  2. 若保持 LoRA 不合并，使用 **`vLLM --enable-lora --max-loras 32 --max-cpu-loras 120`**，24 个不同租户的请求在一个 Batch 内**共同只读取 1 次 `70 GB` 底座权重**（计算 $X W_{\text{base}}$），随后通过 **`Punica / S-LoRA BGMV`（批量收集矩阵向量乘）** 并行加上各自的低秩增量 $X A_i B_i$（每个 `r=32` LoRA 仅 `180 MB`，不到底座的 `0.26%`）！
  3. **唯一应该合并（`merge_and_unload`）的边界**：只有当**某单一微调租户的独占稳态流量已经超过单组副本满载吞吐（如单租户独占 `>65 QPS`）**，无需与其他租户拼车合批时，才将其合并为独立 FP8 模型以省去 `~5%` 的 BGMV 开销。

---

## 三、生产落地 Checklist

- [ ] **严禁盲目 Merge 权重**：只要同一底座（如 `Llama-3.3-70B` 或 `Qwen2.5-72B`）存在 **`≥2` 个中长尾业务微调分支**，严禁导出合并后的完整权重，强制以独立 Safetensors Adapter（`180 MB`）交付上线；
- [ ] **三级 LoRA 缓存配置**：在 `vLLM V1` 开启 `--enable-lora --max-loras 32 --max-cpu-loras 120`，将全量百级 Adapter 预热在主机 Pinned DDR5 中，实现 **`2.4ms` 无感热切换**；
- [ ] **网关租户亲和路由**：在 AI 网关层按请求 Header 中的 `model / lora_id` 执行**带负载边界的一致性哈希（Bounded-Load Consistent Hashing）**，确保 HBM 热槽命中率 `>98.5%`。
