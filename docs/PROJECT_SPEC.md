---

# 项目总体规格书（`PROJECT_SPEC.md` · v2.0）

> **v2.0 架构修订说明（2026-12-10，基于 `0.3.0-alpha` 复盘）**：
> 1. **主检索环境切换为确定性本地维基全库（`wiki18_100w` CPU BM25）**，消除公网爬虫限流/退化与 2018–2026 时效错位对 MARL 消融的干扰；`SearXNG` 保留为可选实时网页/OOD 插件（补齐降级熔断）。
> 2. **收紧为严格 POMDP + 按委派无状态 Searcher**：Searcher 不再读取全局原题，每次 `<delegate>` 启动独立子任务上下文，强制 Coordinator 承担多跳拆解职责并原生对齐 `R1`/`R3` 信用分配。
> 3. **有限时域预算显式马尔可夫化**：统一预算上限为 `max_delegations=4, max_searches_per_task=2, max_searches=8`，在每轮 Observation 中注入剩余额度提示，并同步修复 `split_d_eval` 实体坍缩与 Teacher `<reason>` 蒸馏一致性。

---

## 1. 项目背景与核心目标

本项目是一个面向 **单卡 48GB 显存** 的白盒化 **多智能体强化学习（MARL）** 研究与学习平台，载体为**基于开放域检索引擎的多跳问答（Multi-Hop QA）**。

项目拒绝重型分布式黑盒框架（如 `veRL`），旨在通过高透明度的轻量代码库，完整走通从预训练基座出发的 **`Warmup SFT → MARL (DAPO) → Post-RL 标准 SFT`** 全流程，重点验证以下四个核心问题：

1. **端到端三阶段机理**：观察纯预训练基座如何通过冷启动 SFT 学会多智能体通信协议与推理拆解、通过 DAPO 涌现跨轮协作与搜空回溯策略，以及通过后处理 SFT 固化能力并消除 RL 副作用。
2. **多智能体信用分配与奖励消融**：按 `R0 → R1 → R2 → R3` 渐进叠加奖励函数，观测并解决 MARL 中经典的“搭便车（Free-rider）”“好员工被错杀”与“死循环通信”问题。
3. **MARL 超参动力学**：系统对照 `Shared-LoRA vs. Multi-LoRA`、同步更新 vs. 交替冻结更新、`Token-level vs. Turn-level` 梯度归一化、非对称裁剪（Clip-Higher）与 KL 锚点对策略熵和通信漂移的影响。
4. **先验假设证伪**：在正式训练前通过低成本纯推理探针，检验单智能体 vs. 多智能体边界、基座协议报错率以及 `Pass@1 vs. Pass@8` 的有效梯度空间。

---

## 2. 硬件边界与核心技术栈

* **算力与宿主机约束**：
  * GPU：单机单卡 **48GB VRAM**（RTX 4090，GPU 峰值显存严格控制在 `42GB` 以内）。
  * CPU / RAM / 磁盘：宿主机具备 32 核 CPU、125GB RAM、`/dataset` TB 级存储，**检索服务全量运行于 CPU，零 GPU 显存占用**。
* **基座模型**：本地 `Qwen/Qwen3-8B-Base`（`/dataset/yanluo/Qwen3-8B-base`，`bf16` 冻结常驻约 `16.4GB`）。
* **多智能体参数形态**：**单基座 + Multi-LoRA**（每个角色独立挂载一套 `r=32, alpha=64` LoRA 适配器，支持配置一键切换为 `Shared-LoRA` 对照组）；计算 KL 参考策略时直接 `disable_adapter()`，零额外 Reference 显存开销。
* **推理与训练引擎**：
  * **Rollout**：`vLLM`（开启 `enable_lora=True` 与 `enable_sleep_mode=True`，反向传播前执行 `sleep` 释放 KV Cache）。
  * **Train**：轻量 PyTorch / TRL 白盒训练循环 + `Liger-Kernel`（分块计算 151k 词表 Cross-Entropy，避免 Logits 峰值 OOM）+ `Gradient Checkpointing`。
  * **Teacher 网关**：OpenAI 兼容推理接口（默认 `Qwen3-235B-A22B`，配置存于本地忽略文件 `docs/API-DUT.json`）。
* **Conda 环境**：使用 Conda 环境 `MARL`（Python 3.11 + `pip` 管理依赖）。
* **检索引擎（统一 `BaseRetriever` 抽象）**：
  * **研究主环境（SFT / MARL 消融默认）**：本地 **`wiki18_100w`**（DPR 2018 英文维基百科 ~2,100 万段）CPU BM25 索引（按召回审计结果可选叠轻量 CPU Reranker）。
  * **辅助与扩展检索器**：
    * `SearXNGRetriever`（本地 SearXNG + SQLite 缓存 + `unresponsive_engines` 健康熔断）：保留为可选实时网页/OOD 插件，不作为 MARL 主消融环境。
    * `MuSiQueOracleRetriever`（可选诊断工具）：基于 MuSiQue 自带段落池，仅用于离线单测与语料召回上限诊断。

---

## 3. 项目目录架构

```text
Agentic-RL/
├── PROJECT_SPEC.md                    # 软链指向 docs/PROJECT_SPEC.md
├── docs/
│   ├── PROJECT_SPEC.md                # 本总体规格书（v2.0 唯一真值）
│   ├── HANDOFF_0.3.0-alpha.md         # 0.3.0-alpha 阶段交接记录
│   └── PLAN_PHASE3_REFACTOR.md        # Phase 3A-fix → 3B → 4 长程重构与验收计划
├── configs/
│   ├── base_qwen3_8b.yaml             # 基座路径、检索后端切换、预算、ChatML/LoRA 与 48G 显存配置
│   ├── sft_warmup.yaml                # Stage 1 分角色 Warmup SFT 配置（Phase 3B）
│   └── dapo_marl.yaml                 # Stage 2 多智能体 DAPO 配置（Phase 4）
├── data/
│   ├── raw/                           # 原始 MuSiQue-Ans / Bamboogle（本地缓存）
│   ├── splits/                        # 实体隔离且去坍缩的 split_a / b / c / d / bamboogle_ood (.jsonl)
│   └── cache/                         # searxng_cache.sqlite（仅 live 模式使用）
├── envs/
│   ├── retriever.py                   # BaseRetriever + LocalWikiRetriever（主）+ SearXNGRetriever（可选）
│   ├── protocol.py                    # XML 通信协议、解析器、0-shot 系统提示与多跳/回溯 Teacher Few-shot
│   ├── harness.py                     # 严格 POMDP 2-Agent 消息总线（无状态 Searcher + 预算状态 + 在线 loss_mask）
│   ├── single_agent.py                # Single-Agent ReAct 对照组（同口径预算状态）
│   ├── openai_backend.py              # Teacher OpenAI 兼容网关后端与局部 Qwen Token 对齐
│   └── teacher_config.py              # Teacher 本地配置加载器
├── rewards/
│   ├── metrics.py                     # SQuAD 风格归一化 EM / Token-F1 / 答案别名匹配
│   ├── base.py                        # 奖励组合器（R0/R1/R2/R3 热插拔，Phase 4）
│   └── multihop_rewards.py            # 团队分、子任务局部忠实度、去重与通信惩罚（Phase 4）
├── train/
│   ├── rollout_engine.py              # vLLM Multi-LoRA 并发采样与 Sleep Mode 显存切换
│   ├── run_sft.py                     # Stage 1 & Stage 3 共用的分角色 LoRA SFT 脚本（Phase 3B）
│   └── run_dapo_marl.py               # Stage 2 MARL DAPO 训练主循环（Phase 4）
├── scripts/
│   ├── prepare_data.py                # MuSiQue-Ans 清洗、实体隔离、验证集去坍缩与多跳优先切分
│   ├── build_wiki_index.py            # 本地 wiki18_100w 下载/索引构建与召回率审计脚本
│   ├── smoke_test.py                  # Phase 1 离线冒烟与严格 POMDP loss_mask 零泄漏校验
│   ├── probe_baseline.py              # 零训练 4 探针脚本（G1/G2 协议、归因、Pass@8）
│   ├── smoke_gateway.py               # Teacher 网关与新环境 5 题烟测
│   └── collect_sft_raw.py             # Stage 1 Teacher 原始轨迹断点续采与汇总
└── tests/                             # 无 GPU 离线单测集
```

---

## 4. 核心模块技术规格

### 4.1 数据集与防泄漏切分（`scripts/prepare_data.py`）

* **主数据集**：`MuSiQue-Ans`（原生包含 `2-hop / 3-hop / 4-hop` 标注及 `answer_aliases`）；OOD 测试集预留 `Bamboogle`。
* **时效清洗**：保留对显式相对时间词（`current / currently / now / latest / incumbent / today / present-day` 等）的过滤；主环境切至 `wiki18_100w` 后与 2018–2020 年间 MuSiQue 金标天然对齐（仅在启用 live SearXNG 评测时需额外关注一般现在时态职务题的漂移）。
* **实体隔离四切分**（按归一化标准答案实体分组切分，确保跨切分答案实体与题目 ID 零重叠）：
  * **`Split D`（`split_d_eval`，200 题，来自 `MuSiQue-Dev`，2/3/4 跳均匀 `67/67/66`）**：**必须施加单答案实体题目上限（默认 `max_per_entity <= 2`）**，防止单一高频答案簇垄断评测集，保证唯一答案数与有效样本量充足；所有评测报告必须同时展示 Overall 与 `2/3/4-hop` 分层指标。
  * **`Split A`（`split_a_sft`，1,200 题，按 2/3/4 跳 `480/480/240` 分层）**：Stage 1 Teacher 轨迹合成与 Warmup SFT。
  * **`Split B`（`split_b_rl`，6,000–8,000 题）**：Stage 2 MARL DAPO 在线训练集。**切分顺序优先于 `Split C`**，优先保留稀缺的 3-hop 与 4-hop 题目（结合 Phase 4 训练期按跳数平衡采样，缓解训练集 4-hop 天然长尾偏斜）。
  * **`Split C`（`split_c_rft`，3,000 题）**：Stage 3 Post-RL 拒绝采样（RFT）池。

### 4.2 检索工具层（`envs/retriever.py`）

* **统一抽象**：所有检索后端继承 `BaseRetriever`，返回 `SearchResult(observation, raw_docs, cache_hit)`，通过配置切换，不耦合 Harness 与训练代码。
* **主后端：`LocalWikiRetriever`（`wiki18_100w`）**：
  * 语料存放于 `/dataset` 下共享路径（不进 Git），基于 CPU BM25 索引（默认 Top-3，每段 ~100 词），按本地 `Qwen3` Tokenizer 严格截断至不超过 `512 tokens`（完整保留 3 段 100 词维基正文，避免段落尾部被截断）。
  * **确定性与零显存**：相同 Query 返回严格一致结果，延迟稳定在数十毫秒级，支持高并发 Group Rollout，不占用 GPU 显存。
  * **单子任务内 `[Doc ID]` 连续递增**：同一委派子任务内第 1 次搜索编号 `[Doc 1]..[Doc 3]`，第 2 次搜索延续编号 `[Doc 4]..[Doc 6]`，确保 Searcher 在 `<report>` 中的引用编号在 Phase 4 `R1` 核验时绝对无歧义。
  * **召回审计驱动升级**：先落地纯 CPU BM25 并实测 20–50 题实体召回率；仅当纯 BM25 召回不足成为显著瓶颈时，再叠加轻量 CPU Reranker（BM25 Top-30 → Top-3）。
* **可选扩展后端：`SearXNGRetriever`**：
  * 保留 SQLite 查询缓存、客户端并发信号量与超时重试。
  * **健康熔断红线**：若响应包含关键引擎失效/限流（`unresponsive_engines` 导致退化或仅剩异常单引擎），禁止静默写入持久化缓存并显式暴露错误/退化标记。

### 4.3 严格 POMDP 多智能体协议与 Harness（`envs/protocol.py` + `envs/harness.py`）

采用 **严格 POMDP 2-Agent（Coordinator + 无状态 Searcher）** 闭环，接口预留第 3 角色（`Verifier`）插槽：

* **角色信息边界（严格 POMDP）**：
  * **Agent A（`coordinator` 主控规划者）**：持有原始全局 `Question` 与历史 `<delegate>` / `Searcher report`，**绝不接触原始检索文档噪声**。合法动作二选一：
    * 派发子任务：`<reason>...</reason><delegate>自包含的单一聚焦子问题或待查实体</delegate>`
    * 输出终答：`<reason>...</reason><answer>精简最终答案</answer>`
  * **Agent B（`searcher` 检索执行者）**：**隐藏原始全局 `Question`，且按每次 `<delegate>` 无状态重置上下文**（仅在当次委派的最多 2 次检索之间保持上下文记忆）。因此 Coordinator 必须传递自包含的子任务（含上一跳已查出的中间实体），从结构上阻断 Coordinator 搭便车，并使 `R1`/`R3` 子任务级信用归因干净解耦。合法动作二选一：
    * 调用检索：`<reason>...</reason><search>精确检索关键词</search>`
    * 汇报证据：`<reason>...</reason><report>带 [Doc ID] 出处的精简证据摘要（若未查到需明确说明缺失信息）</report>`
* **有限时域马尔可夫预算门控**：
  * 统一预算上限：`max_delegations = 4`，`max_searches_per_task = 2`，`max_searches = 8`（`4 × 2` 严格一致，无跨委派余量错位）。
  * **显式状态注入**：Harness 在每条发给 Coordinator、Searcher（以及对照组 `SingleAgentHarness`）的 Observation 中显式附带当前剩余预算提示（当剩余额度为 `0` 时明确提示本轮必须 `<report>` 或 `<answer>`）。
  * **硬拦截不变**：若策略仍发出超预算动作、解析失败或越权标签，立即终止并标记对应 `termination_reason`（`delegation_limit` / `search_limit` / `protocol_error`），保留干净的 RL 违规惩罚边界。
* **在线 Token 级轨迹数据结构**：
  * `EpisodeResult` 记录 **1 条 Coordinator `AgentTrajectory`** + **$K$ 条独立 `SearcherSubTrajectory`**（$0 \le K \le 4$，每条绑定 `delegation_idx`、`delegation_text`、`report_text`、`raw_docs`、`search_queries` 与完整 `AgentTrajectory`）。
  * 所有轨迹必须在交互发生时以 Token ID 列表增量拼接生成，严禁事后正则反推：
    * `input_ids`：完整 ChatML 上下文 Token IDs（Searcher 无连续 `user` 消息畸形）。
    * `loss_mask`：仅该角色自身生成的 Token（**必须包含结尾止停词 `<|endoftext|>`（ID `151643`）**）为 `1`，其余（System Prompt、用户问题、委派指令、预算提示、检索 Observation）全部为 `0`。
    * `logprobs`：Rollout 阶段旧策略 logprob。
    * `turn_spans`：每轮发言的 `(start_idx, end_idx)`，用于支持 `Turn-level` 梯度归一化。

### 4.4 Stage 1 Teacher 蒸馏与 SFT 一致性规范（Phase 3A-fix → 3B）

* **短 `<reason>` 推理链必备**：Teacher 采集与学生 SFT 轨迹必须稳定包含简洁 `<reason>...</reason>`（2–4 句），该标签承载可见的协议推理。Teacher 可在 `enable_thinking=False` 时继续输出它。真实烟测以 `reason_block_rate` 统计完整推理块的轮次占比，验收要求为 100%。
* **Few-shot 教学对齐**：Teacher 使用的 Few-shot 必须覆盖 **（1）2-hop+ 递进拆解**、**（2）首轮搜空改写与回溯汇报**、**（3）全程统一带 `<reason>`** 与**预算收尾示范**。
* **SFT 导出 0-shot 对齐红线**：Phase 3B 将 Teacher 原始轨迹转为 Stage 1 SFT 训练集时，**必须剥离 Teacher 的 Few-shot 前缀**，严格重构为学生推理期使用的 **0-shot `SYSTEM_PROMPTS`**，避免训练/RL 推理提示词错配。
* **单轮长度预算对齐**：对齐 Teacher 采集与学生 vLLM Rollout 的单轮 `max_new_tokens`（如统一 `384` 或 `512`），防止学生在 RL 期因复现 Teacher 风格触发 `generation_length` 截断。

### 4.5 渐进式奖励与 MARL DAPO 路线（Phase 4 实施）

* **渐进消融阶梯**：
  * `R0`：纯团队共享结果分（`0.7 * Token-F1 + 0.3 * EM`，取 `answer_aliases` 最大值；协议/预算违规归零）。
  * `R1`：叠加角色局部信用（绑定 `SearcherSubTrajectory` 的证据命中与 `[Doc ID]` 引用忠实度分 + Coordinator 规范拆解派单分）。
  * `R2`：叠加重复查询惩罚与通信轮次/软超长惩罚。
  * `R3`：固定上游 `<delegate>` 对无状态 Searcher 进行组内反事实重采样，剥离单角色边际优势。
* **DAPO 关键可配置项**：非对称裁剪（`eps_low=0.20, eps_high=0.28`）、小系数 KL 锚点（默认可调 `beta=0.0` 或 `0.01`）、动态采样过滤（过滤组内方差为 0 的全对/全错组，带最大重采上限）、`Token-level` vs `Turn-level` 归一化切换、按跳数均衡批次采样。

---

## 5. 研发里程碑与工程红线

### 阶段划分

* **Phase 1（已完成，`0.1.0`）**：工程脚手架 + `MuSiQue-Ans` 初步切分 + SearXNG 客户端 + 初版 2-Agent Harness + 冒烟测试。
* **Phase 2（已完成，`0.2.0`）**：vLLM Multi-LoRA + Sleep Mode 48GB 显存验证 + 纯 Base 零训练 4 探针（证实 Stage 1 SFT 必要性）。
* **Phase 3A（已完成断点，`0.3.0-alpha`）**：Teacher OpenAI 网关打通与 5 题烟测，暴露检索退化、验证集坍缩、POMDP 泄漏及旧思考标签缺失问题。
* **Phase 3A-fix（已完成，`0.3.0-beta`）**：按 v2.0 规格重构——落地本地 `wiki18_100w` Tantivy BM25 检索器、重构 `split_d_eval`/`split_b_rl`/`split_c_rft`、升级严格 POMDP 无状态 Searcher + 预算状态、迁移 `<reason>` 协议与多跳 Few-shot 并通过新环境烟测验收。
* **Phase 3B（已完成，`0.4.0`）**：完成 v2.0 纯 Base 对照基线、全量 1,200 题 `split_a_sft` 采集、角色不对称 0-shot SFT 漏斗导出（206 Coord / 2,982 Searcher）、定位并修复纯基座 `151645 → 151643` 冻结 `lm_head` 止停塌缩、完成双角色 LoRA SFT 训练并通过 0-shot 4 探针验收（协议报错 `0%`、`Pass@8 = 50%`、有效梯度区 `46.67%`）。
* **Phase 4（当前待启动）**：Stage 2 MARL DAPO 消融实验（`R0→R3` + 超参对照）与 Stage 3 Post-RL 标准 SFT。

### 编码硬约束（Engineering Guardrails）

1. **Tokenizer 止停对齐**：`Qwen3-8B-Base` 冻结 `lm_head` 中 `<|im_end|>`（`151645`）范数坍缩且与未使用字节 token 重合（`cos=1.0`），因此所有助手轮必须统一使用原生 EOS **`<|endoftext|>`（ID `151643`）** 作为生成停止词并在 `loss_mask` 中标记为 `1`（`system`/`user` 上下文框架仍保留标准 ChatML `<|im_start|>...<|im_end|>\n`）。
2. **禁止事后正则算 Mask**：Coordinator 与每条 `SearcherSubTrajectory` 的 `loss_mask` 必须由 `harness.py` 在增量拼接 Token IDs 时同步生成。
3. **显存安全**：任何涉及 `Qwen3`（词表 ~151k）的训练脚本禁止直接物化完整 `[B, L, V]` float32 Logits，必须使用分块计算 / `Liger-Kernel`；检索服务必须纯 CPU 运行，零 GPU 显存开销。
4. **测试隔离**：所有开发期单元测试必须支持 Mock LLM 与离线 Mock Retriever 模式，确保无 GPU 占用时即可 100% 跑通协议、检索封装、严格 POMDP 隔离与 `loss_mask` 校验。
5. **训练/推理提示词严格一致**：SFT 导出必须剥离 Teacher Few-shot，保证 Stage 1 SFT、Stage 2 DAPO 与 0-shot 评测使用完全一致的系统提示词与预算观察格式。
