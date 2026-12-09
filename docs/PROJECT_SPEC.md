
---

# 第一部分：项目总体规格书（`PROJECT_SPEC.md`）

## 1. 项目背景与核心目标

本项目是一个面向 **单卡 48GB 显存** 的白盒化 **多智能体强化学习（MARL）** 研究与学习平台，载体为**基于实时网页检索的多跳问答（Multi-Hop QA）**。

项目拒绝重型分布式黑盒框架（如 `veRL`），旨在通过高透明度的轻量代码库，完整走通从预训练基座出发的 **`Warmup SFT → MARL (DAPO) → Post-RL 标准 SFT`** 全流程，重点验证以下四个核心问题：

1. **端到端三阶段机理**：观察纯预训练基座如何通过冷启动 SFT 学会多智能体通信协议、通过 DAPO 涌现跨轮协作与纠错策略，以及通过后处理 SFT 固化能力并消除 RL 副作用。
2. **多智能体信用分配与奖励消融**：按 `R0 → R1 → R2 → R3` 渐进叠加奖励函数，观测并解决 MARL 中经典的“搭便车（Free-rider）”“好员工被错杀”与“死循环通信”问题。
3. **MARL 超参动力学**：系统对照 `Shared-LoRA vs. Multi-LoRA`、同步更新 vs. 交替冻结更新、`Token-level vs. Turn-level` 梯度归一化、非对称裁剪（Clip-Higher）与 KL 锚点对策略熵和通信漂移的影响。
4. **先验假设证伪**：在正式训练前通过低成本纯推理探针，检验单智能体 vs. 多智能体边界、基座协议报错率以及 `Pass@1 vs. Pass@8` 的有效梯度空间。

---

## 2. 硬件边界与核心技术栈

* **算力约束**：单机单卡 **48GB VRAM**（GPU 峰值显存需严格控制在 42GB 以内）。
* **基座模型**：`Qwen/Qwen3-8B-Base`（`bf16` 冻结常驻约 16.4GB）。
* **多智能体参数形态**：**单基座 + Multi-LoRA**（每个角色独立挂载一套 `r=32, alpha=64` LoRA 适配器，支持配置一键切换为 `Shared-LoRA` 对照组）；计算 KL 参考策略时直接 `disable_adapter()`，零额外 Reference 显存开销。
* **推理与训练引擎**：
* **Rollout**：`vLLM`（开启 `enable_lora=True` 与 `enable_sleep_mode=True`，反向传播前执行 `sleep` 释放 KV Cache）。
* **Train**：轻量 PyTorch / TRL 白盒训练循环 + `Liger-Kernel`（分块计算 151k 词表 Cross-Entropy，避免 Logits 峰值 OOM）+ `Gradient Checkpointing`。
* **conda环境**：使用conda环境MARL，使用pip管理环境

* **检索引擎**：本地已部署的 **SearXNG**（服务端已有限流）+ 客户端 **SQLite 持久化查询缓存** + 异步并发控制。

---

## 3. 项目目录架构

```text
marl-multihop/
├── PROJECT_SPEC.md               # 本总体规格书
├── configs/
│   ├── base_qwen3_8b.yaml        # 基座路径、SearXNG 地址、ChatML/LoRA 与 48G 显存预算
│   ├── sft_warmup.yaml           # Stage 1 分角色 Warmup SFT 配置
│   └── dapo_marl.yaml            # Stage 2 多智能体 DAPO 配置
├── data/
│   ├── raw/                      # 原始下载的 MuSiQue-Ans / Bamboogle
│   ├── splits/                   # 实体严格隔离的 split_a / b / c / d (.jsonl)
│   └── cache/                    # searxng_cache.sqlite 持久化检索缓存
├── envs/
│   ├── retriever.py              # SearXNG 客户端 + SQLite 缓存 + Token 截断
│   ├── protocol.py               # XML 通信协议定义、严格解析器与越权检测
│   └── harness.py                # 2-Agent 消息总线（预留 Verifier）+ 在线 Token 级 loss_mask 记录
├── rewards/
│   ├── base.py                   # 奖励组合器（支持 R0/R1/R2/R3 开关热插拔）
│   └── multihop_rewards.py       # EM/Token-F1、角色局部忠实度、去重与通信/超长惩罚
├── train/
│   ├── run_sft.py                # Stage 1 & Stage 3 共用的分角色 LoRA SFT 脚本
│   ├── rollout_engine.py         # vLLM Multi-LoRA 并发采样与 Sleep Mode 显存切换
│   └── run_dapo_marl.py          # Stage 2 MARL DAPO 训练主循环（同步/交替、Token/Turn 归一化）
└── scripts/
    ├── prepare_data.py           # MuSiQue-Ans 清洗、去时变题与实体隔离切分
    ├── smoke_test.py             # Day-1 端到端冒烟与 loss_mask 零泄漏校验
    └── probe_baseline.py         # 零训练 4 探针脚本（协议压测、单多对比、归因、Pass@8）

```

---

## 4. 核心模块技术规格

### 4.1 数据集与防泄漏切分（`scripts/prepare_data.py`）

* **主数据集**：`MuSiQue-Ans`（原生包含 `2-hop / 3-hop / 4-hop` 标注及 `answer_aliases`）；OOD 测试集预留 `Bamboogle`。
* **实时网页适配清洗**：过滤含 `current / currently / now / latest / incumbent / today` 等时效敏感词的样本，避免实时 SearXNG 搜出最新事实却被旧标注误判 0 分。
* **实体隔离四切分**（按归一化标准答案实体分组切分，确保测试集答案实体零泄漏）：
* `Split A`（1,200 题，按 2/3/4 跳 4:4:2 分层）：Stage 1 Teacher 轨迹合成与 Warmup SFT。
* `Split B`（6,000–8,000 题）：Stage 2 MARL DAPO 在线训练集。
* `Split C`（3,000 题）：Stage 3 Post-RL 拒绝采样（RFT）池。
* `Split D`（200 题，来自 `MuSiQue-Dev` 按跳数均匀抽样）：全程隔离验证/测试集。



### 4.2 检索工具层（`envs/retriever.py`）

* **查询归一化与 SQLite 缓存**：对 Query 做小写化、去首尾与多余空格后作为主键。所有检索先查 `data/cache/searxng_cache.sqlite`，命中则直接返回（延迟小于 5 ms），未命中再请求本地 SearXNG 并落盘。
* **限流保护与容错**：内置客户端并发信号量（可配置）、超时重试与异常兜底（网络/限流失败返回明确错误文本而非抛出未捕获异常中断 Rollout）。
* **Observation 长度硬截断**：默认取 Top-3 至 Top-5 结果的 `title + snippet`，按 `Qwen3` Tokenizer 严格截断至不超过 `350 tokens`，统一格式化为 `[Doc 1] ...` 供下游引用核验。

### 4.3 多智能体角色协议与 Harness（`envs/protocol.py` + `envs/harness.py`）

采用 **2-Agent（Coordinator + Searcher）** 作为第一阶段核心闭环，代码接口预留第 3 角色（`Verifier`）插槽：

* **Agent A（`coordinator` 主控规划者）**：不直接接触原始网页噪声，只与 Searcher 通信。合法动作二选一：
* 派发子任务：``<think>...</think><delegate>子问题或待查实体</delegate>``
* 输出终答：``<think>...</think><answer>精简最终答案</answer>``


* **Agent B（`searcher` 检索执行者）**：接收子任务后最多调用 2 次检索，提纯后汇报。合法动作二选一：
* 调用检索：``<think>...</think><search>检索关键词</search>``
* 汇报证据：``<think>...</think><report>带 [Doc ID] 出处的精简证据摘要</report>``


* **硬预算门控**：单局 `max_delegations = 4`，单次子任务 `max_searches_per_task = 2`；任何解析失败或越权动作（如 Coordinator 输出 `<search>`、Searcher 输出 `<answer>`）立即标记 `termination_reason="protocol_error"` 并终止。
* **在线 Token 级轨迹数据结构**：Harness 必须在交互发生时以 Token ID 列表增量记录每个角色的局部视角轨迹（POMDP），绝不在事后用正则反推：
* `input_ids`: 完整上下文 Token IDs
* `loss_mask`: 仅该角色自身生成的 Token（**必须包含结尾 `<|im_end|>**`）为 `1`，其余（System Prompt、用户问题、队友消息、检索 Observation）全部为 `0`
* `logprobs`: Rollout 阶段旧策略 logprob
* `turn_spans`: 每轮发言的 `(start_idx, end_idx)`，用于支持 `Turn-level` 梯度归一化



### 4.4 渐进式奖励与 MARL DAPO 路线（Phase 2–4 实施）

* **渐进消融阶梯**：
* `R0`：纯团队共享结果分（`0.7 * Token-F1 + 0.3 * EM`，取 `answer_aliases` 最大值；协议错误归零）。
* `R1`：叠加角色局部信用（Searcher 证据命中与忠实度分 + Coordinator 规范派单分）。
* `R2`：叠加重复查询惩罚与通信轮次/软超长惩罚。
* `R3`：固定上游指令对下游进行组内反事实采样，剥离单角色边际优势。


* **DAPO 关键可配置项**：非对称裁剪（`eps_low=0.20, eps_high=0.28`）、小系数 KL 锚点（默认可调 `beta=0.0` 或 `0.01`）、动态采样过滤（过滤组内方差为 0 的全对/全错组，带最大重采上限防死循环）、`Token-level` vs `Turn-level` 归一化切换。

---

## 5. 研发里程碑与工程红线

### 阶段划分

* **Phase 1（当前）**：工程脚手架 + `MuSiQue-Ans` 清洗切分 + 带 SQLite 缓存的 SearXNG 工具 + 2-Agent Harness + 冒烟测试。
* **Phase 2**：零训练 4 探针摸底（协议压测、单多智能体对照、失败归因、`Pass@1 vs Pass@8` 扫描）。
* **Phase 3**：Stage 1 Warmup SFT（含首轮搜空回溯样本）与过拟合验收。
* **Phase 4**：Stage 2 MARL DAPO 消融实验（`R0→R3` + 超参对照）与 Stage 3 Post-RL 标准 SFT。

### 编码硬约束（Engineering Guardrails）

1. **Tokenizer 止停对齐**：`Qwen3-8B-Base` 必须显式将 ChatML 的 `<|im_end|>` 设为生成停止词，且在 `loss_mask` 中标记为 `1`。
2. **禁止事后正则算 Mask**：所有角色的 `loss_mask` 必须由 `harness.py` 在增量拼接 Token IDs 时同步生成。
3. **显存安全**：任何涉及 `Qwen3`（词表 ~151k）的训练脚本禁止直接物化完整 `[B, L, V]` float32 Logits，必须预留分块计算 / `Liger-Kernel` 接口。
4. **测试隔离**：所有开发期单元测试必须支持 Mock LLM 模式，确保无 GPU 占用时即可 100% 跑通协议、缓存与 `loss_mask` 校验。

---
