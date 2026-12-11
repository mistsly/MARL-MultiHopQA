# Phase 3A-fix → 3B → 4 长程重构与指导计划（`PLAN_PHASE3_REFACTOR.md`）

> **维护者角色**：主架构与研究指导（聚焦思辨、接口契约、实验有效性与验收红线；具体编码可按步派发给 Coding Agent 执行后审校）。
> **基准断点**：`0.3.0-alpha`（Git Commit `f1780d8`）。
> **唯一规格真值**：[PROJECT_SPEC.md](./PROJECT_SPEC.md)（v2.0）。

---

## 0. 全局进度看板（长程任务状态追踪）

- [x] **Step 0 · 架构定调与基线固化**（2026-12-10）
  - [x] 提交并打标 `0.3.0-alpha`（`f1780d8`）作为重构前可回退断点
  - [x] 修订 `docs/PROJECT_SPEC.md` 至 v2.0
  - [x] 落盘本长程计划 `docs/PLAN_PHASE3_REFACTOR.md`
- [x] **Step 1 · 数据切分重构 + 本地 `wiki18_100w` 检索器落地**（2026-12-10）
  - [x] `split_d_eval` 达到 200/200 唯一答案实体；`split_c_rft` 预留 `2,000 / 800 / 200` 多跳配额，`split_b_rl` 保留 `3,035` 道 3 跳与 `731` 道 4 跳；四切分 ID 与答案实体零重叠
  - [x] 完成 21,015,324 段全量 Tantivy BM25 建库（`/dataset/yanluo/Wiki18-100w/tantivy_index`，~14 GiB，5m35s）
  - [x] 40 题召回审计（查询侧停用词过滤 + NFC/NFD 兼容 + `metrics.py` NFKC 归一化）：实体 Top-3/Top-5 `62.5% / 67.5%`，支撑 Top-3/Top-5 `47.5% / 52.5%`，均值延迟 `14.0 ms`（P95 `24.3 ms`）→ **裁决：不上 CPU Reranker**
- [x] **Step 2 · 严格 POMDP Harness + 预算 MDP + 协议/Few-shot 重构**（2026-12-10）
  - [x] `SearcherSubTrajectory` 按委派无状态隔离、隐藏原题（含 Coordinator 复读原题硬拦截）、子任务内 `[Doc ID]` 连续递增
  - [x] G1/G2 双向有限时域预算注入与硬门控；重写多跳/回溯/全程 `<think>` Few-shot；单轮上限对齐 `384 tokens`；53 项单测与 `smoke_test.py` 全过
- [x] **Step 3 · Teacher `<reason>` 机制验证 + 新环境 5 题烟测验收**（2026-12-10）
  - [x] 实证定位 Qwen3 模板会剥离历史 `<think>` 块且当前网关不返回原生 `reasoning_content`；协议思考标签统一迁移为 `<reason>...</reason>`
  - [x] Teacher 默认并发降至 `2`，网关补齐 `HTTP 429` 共享抖动退避与 `Retry-After`（最多 6 次重试）
  - [x] 5 题新环境烟测达标：协议通过率 **100%**（0 协议错 / 0 网关错，7 次 429 全恢复）、`<reason>` **60/60 轮 100%**（均长 52.1 / 最大 153 tokens）、终答率 **100%**，多跳拆解与跨轮回溯行为清晰涌现
- [x] **Phase 3B · 新口径 Base 对照基线 + 50 题 Pilot → 1,200 题采集 + 过滤漏斗 + Stage 1 SFT**（2026-12-11，`0.4.0`）
  - [x] v2.0 纯 `Qwen3-8B-Base` 4 探针基线完成（`outputs/phase2_probes_v2`）：G2 EM `11.67%` vs G1 `1.67%`（7 倍碾压），协议报错率 `3.33%`，撞委派上限 `23.33%`，`Pass@8 = 13.33%`（`k=0` 死亡区 `86.67%`）
  - [x] 50 题 Pilot 审计完成，放宽 `max_obs_tokens: 350 → 512` 并补全 Searcher 禁外部常识约束
  - [x] `scripts/build_sft_dataset.py` 与 `train/run_sft.py`（Liger-Kernel + Warmup/Cosine + 峰值显存监控）完成实现与 4090 CUDA 烟测
  - [x] 全量 1,200 题采集完成（`outputs/phase3_raw_v2/qwen3_235b_512_raw.jsonl`，0 `backend_error`）→ 导出 0-shot SFT 数据（206 Coordinator / 2,982 Searcher，3,188/3,188 零掩码泄漏）
  - [x] 定位 `Qwen3-8B-Base` 冻结 `lm_head` 中 `<|im_end|>`（151645）坍缩根因并切换为 `<|endoftext|>`（151643），单进程连续显存占位完成双角色 LoRA SFT（峰值 `17.16 / 17.69 GiB`）并通过 0-shot 4 探针验收：**协议报错 `0%`、撞限 `0%`、G2 EM `18.33%` / F1 `26.94%`、`Pass@8 = 50.0%`、有效梯度区 `1<=k<=7 = 46.67%`**
- [ ] **Phase 4 · Stage 2 MARL DAPO（`R0→R3` & 超参消融）+ Stage 3 Post-RL SFT**（下一阶段，待确认启动）

---

## 1. 核心架构决策记录（ADR · 禁止后续 Coding Agent 擅自回退）

| 编号 | 决策主题 | 最终结论 | 决策依据（Why） |
|---|---|---|---|
| **ADR-1** | 检索主环境 | 切换为本地 **`wiki18_100w`**（~2,100 万维基段落）纯 CPU BM25；`SearXNGRetriever` 降级为可选实时/OOD 插件（需补健康熔断） | 实测 SearXNG 在并发下 `google cse` 挂起、`duckduckgo` 触发 CAPTCHA，退化为单 Bing 返回垃圾页并污染 SQLite；且 2026 实时网页与 2018–2020 MuSiQue 金标存在系统性时效错位、SERP 摘要信息截断严重。本地 `wiki18_100w` 确定性、零显存、零限流、时间对齐，宿主机具备 2.5TB `/dataset` 与 118GiB 可用 RAM，适合数万局 RL 消融。 |
| **ADR-2** | 检索精度演进策略 | 先落地纯 CPU BM25 并做 **20–50 题召回率审计**；仅当纯 BM25 召回不足成为主瓶颈时，再叠加轻量 CPU Reranker | 遵循“证据驱动复杂度”原则，先验证最简单零显存基线，避免过早引入不必要的 Reranker 延迟与依赖。 |
| **ADR-3** | POMDP 角色隔离 | **Searcher 隐藏全局 `Question`，且按每次 `<delegate>` 无状态重置上下文**（仅在当次委派的最多 2 次检索间保留记忆） | 若 Searcher 可见原题，Coordinator 易退化为“复读原题”的搭便车者，2-Agent 分工失去物理意义。按委派无状态隔离强迫 Coordinator 传递自包含子任务（含中间实体），同时天然解耦子任务轨迹，为 Phase 4 `R1`（子任务局部忠实度）与 `R3`（固定委派反事实重采样）提供干净接口，且消除 Searcher 连续 `user` 消息畸形与长上下文膨胀。 |
| **ADR-4** | 有限时域预算与 MDP 完备性 | 统一预算 `max_delegations=4, max_searches_per_task=2, max_searches=8`；所有角色（含 `SingleAgentHarness`）的 Observation 显式注入剩余预算；违规仍硬终止 | 消除原先 `4×2=8 > max_searches=6` 的错位；将剩余步数纳入状态使有限时域环境满足马尔可夫性；保留硬拦截使 RL 违规惩罚清晰不可绕过。 |
| **ADR-5** | 数据与评测重构 | `split_d_eval` 强制单答案实体上限（`max_per_entity <= 2`）；`split_b_rl` 优先于 `split_c_rft` 获取稀缺 3/4-hop 题；旧 `0.2.0` 探针数据仅作历史参考，新架构落地后补跑新口径基线 | 原 `split_d_eval` 200 题坍缩为仅 48 个唯一答案（单一过时实体占 Probe 1 3-hop 的 55%），评测失真严重。 |
| **ADR-6** | Teacher 蒸馏与 SFT 一致性 | 必须恢复 Teacher 短 `<think>`（2–4 句）、重写“多跳拆解 + 搜空回溯” Few-shot；**Phase 3B 导出 SFT 时必须剥离 Few-shot 前缀对齐 0-shot `SYSTEM_PROMPTS`**；对齐 Teacher/Student 单轮 `max_new_tokens` | 原 `enable_thinking=False` 导致 29 轮烟测 0 次 `<think>`，且单轮 Few-shot 诱发 Teacher 把 4-hop 原题打包成 1 条委派；SFT 与 RL 提示词不一致会引入严重分布偏移。 |
| **ADR-7** | 共享 GPU 显存连续占位防抢占 | 在多阶段训练/评测切换（如 `coord SFT → search SFT → vLLM probe`）及 Phase 4 `vLLM.sleep()` 切换训练的短暂释放窗口，通过受控显存占位或同进程平滑交接保持合理显存占用，避免多用户环境下被其他任务趁隙挤掉 | 本机为多用户共享 48GB 4090，权重重载或 vLLM 休眠瞬间若显存骤降，极易被外部新任务抢占导致 OOM 中断长程训练。 |
| **ADR-8** | 纯基座冻结 `lm_head` 助手止停词对齐 | 助手轮止停 token 由 `<|im_end|>`（151645）切换为 `Qwen3-8B-Base` 原生 EOS **`<|endoftext|>`（151643）**；`system`/`user` 框架仍保持 `<|im_start|>...<|im_end|>\n` | 实测 `Qwen3-8B-Base` 冻结 `lm_head` 中 `W[151645]` 范数坍缩（`0.4009`）且与未使用字节 token `177..185`（``）余弦相似度严格为 `1.0000`，导致冻结 `lm_head` 的 LoRA 60/60 局吐乱码失控；而 `W[151643]` 范数 `1.8077` 且方向唯一，切换后 0-shot 协议报错率立刻从 `100%` 降至 `0.00%`，且零额外显存/Adapter 体积开销，完整保留 `disable_adapter()` 零参考显存 KL 特性。 |

---

## 2. 分步执行规格与验收门控（可直接派生 Coding Agent 任务单）

### Step 1：数据切分重构 + 本地 `wiki18_100w` 检索器落地

#### 1.1 目标与边界
* 重构 `scripts/prepare_data.py`，彻底消除 `split_d_eval` 答案簇坍缩，并优化 `split_b_rl` 的多跳配比。
* 落地本地 `wiki18_100w` CPU BM25 索引构建与检索封装（`LocalWikiRetriever`），通过 `configs/base_qwen3_8b.yaml` 配置选择后端（默认 `wiki_bm25`）。
* 给现有 `SearXNGRetriever` 补齐 `unresponsive_engines` 降级保护（降级响应禁止写入缓存），清理已被垃圾污染的 `data/cache/searxng_cache.sqlite`。

#### 1.2 核心接口与设计约束
* **数据切分（`scripts/prepare_data.py`）**：
  * 保持跨 4 个切分（`split_a_sft`, `split_b_rl`, `split_c_rft`, `split_d_eval`）的**归一化答案实体严格零重叠**与 **ID 零重叠**。
  * `split_d_eval`（200 题，2/3/4 跳 `67/67/66`）：强制同一归一化答案实体最多入选 `2` 题（优先 `1` 题，若特定跳数实体不足再放宽至 `2` 题），脚本输出必须打印各切分**唯一答案实体数**与**单实体最大题数**。
  * 训练集切分顺序调整为：`split_a_sft (1,200)` → `split_b_rl (6,000–8,000，优先吸纳剩余 3/4-hop 实体组)` → `split_c_rft (3,000)`。
* **本地维基检索（`envs/retriever.py` + `scripts/build_wiki_index.py`）**：
  * 语料与索引落盘至 `/dataset/yanluo/wiki18_100w/`（严禁放进仓库目录）。
  * 实现 `LocalWikiRetriever(BaseRetriever)`：
    * 纯 CPU 运行，零 GPU 显存占用；支持异步安全调用（`asyncio.to_thread` 或线程安全检索器，适配并发 Rollout）。
    * `search_with_docs(query, *, doc_id_start=1)` 支持起始 `[Doc ID]` 偏移参数（默认 `1`），使同一委派子任务内第 1 搜输出 `[Doc 1..3]`、第 2 搜输出 `[Doc 4..6]`，彻底消除跨轮引用编号冲突。
    * 沿用本地 `Qwen3` Tokenizer 的 `max_obs_tokens=350` 严截断。
  * **配置工厂**：`configs/base_qwen3_8b.yaml` 新增 `retriever.backend: "wiki_bm25"`（可选 `"searxng"` / `"musique_oracle"`），提供统一构造工厂 `build_retriever(config, tokenizer)`，避免各脚本重复拼装。

#### 1.3 验收门控（Step 1 Pass Criteria）
1. `prepare_data.py` 复跑通过：`split_d_eval` 唯一答案数 **≥ 150**（原为 48），单实体最大题数 **≤ 2**，跨切分实体零重叠断言通过。
2. 本地 `wiki18_100w` BM25 索引构建完成并可离线查询：单次查询延迟（热态）**< 100 ms**，零 GPU 显存占用，相同 Query 两次调用输出逐字符一致。
3. **召回率审计实验（关键决策门控）**：从新 `split_d_eval` 抽样 30–50 题（覆盖 2/3/4 跳），使用题目中的实体/子问题查询本地 BM25 Top-3 / Top-5，统计首跳实体与支撑事实命中率，形成简报——由指导者评审决定直接进入 Step 2，还是叠加轻量 CPU Reranker。
4. `pytest` 新增 `LocalWikiRetriever`（Mock 索引）与 `SearXNGRetriever` 降级不入库单测，全部通过。

---

### Step 2：严格 POMDP Harness + 预算 MDP + 协议与 Few-shot 重构

#### 2.1 目标与边界
* 重构 `envs/harness.py` 为**严格 POMDP（Searcher 隐藏原题 + 按委派无状态重置）**并升级 `EpisodeResult` 多子轨迹结构。
* 为 `TwoAgentHarness` 与 `SingleAgentHarness` 双向引入有限时域剩余预算提示，统一 `max_searches = 8`。
* 重写 `envs/protocol.py` 的 0-shot 系统提示词与 Teacher 多跳/回溯 Few-shot。
* 更新 `scripts/smoke_test.py`、`scripts/probe_baseline.py`、`scripts/collect_sft_raw.py` 适配新轨迹数据结构。

#### 2.2 核心接口与设计约束
* **轨迹数据结构升级（`envs/harness.py`）**：
  * 新增 `SearcherSubTrajectory` 数据类：
    * `delegation_idx: int`（从 0 或 1 计数，全链路统一）
    * `delegation_text: str`
    * `trajectory: AgentTrajectory`（该次委派的独立完整 `input_ids / loss_mask / logprobs / turn_spans`）
    * `search_queries: list[str]`
    * `raw_docs: list[dict]`
    * `report_text: str | None`
    * `termination_reason: str`（`"reported"` / `"search_limit"` / `"protocol_error"` / `"backend_error"`）
  * `EpisodeResult` 持有：
    * `coordinator_trajectory: AgentTrajectory`
    * `searcher_trajectories: list[SearcherSubTrajectory]`
    * （可保留只读兼容属性或彻底迁移调用方，确保无隐式静默旧语义残留。）
* **严格 POMDP 信息边界（硬不变量）**：
  * Coordinator 上下文包含：`System Prompt` →（仅 Teacher 模式下 Few-shot）→ `Question: ... [Budget: 4 delegations left]` → 循环（`<delegate>` → `Searcher report: ... [Budget: k delegations left]`）→ `<answer>`。
  * Searcher 每次 `<delegate>` 启动全新上下文：`System Prompt` →（仅 Teacher 模式下 Few-shot）→ `Task: <delegation_text>\n[Budget: 2 searches left for this task]` → 循环（`<search>` → `Search observation:\n[Doc ...]\n[Budget: m searches left...]`）→ `<report>`。
  * **强断言**：Searcher 的 `input_ids` 中**绝不包含**原始 `Question` 文本，且**绝不出现**连续两条 `user` 消息；同一子任务内第 2 次检索的 `[Doc ID]` 严格接续第 1 次检索结束编号。
  * **余量为 0 的收尾提示**：
    * Coordinator 剩余 `0` 次委派时：`[Budget: 0 delegations left. You must output <answer> now.]`
    * Searcher 剩余 `0` 次检索时：`[Budget: 0 searches left. You must output <report> now with available evidence or state what is missing.]`
  * 若策略在余量为 0 时仍违规发出 `<delegate>` 或 `<search>`，硬门控照常拦截并终止（`delegation_limit` / `search_limit`），保留干净的 RL 惩罚边界。
* **协议与 Few-shot 重写（`envs/protocol.py`）**：
  * `COORDINATOR_SYSTEM_PROMPT` 与 `SEARCHER_SYSTEM_PROMPT` 明确角色边界（Coordinator 必须发自包含子任务、不可假设 Searcher 见过原题；Searcher 只能基于收到的 Task 检索并用 `[Doc ID]` 汇报，未找到则诚实汇报缺失点）。
  * `FEW_SHOT_MESSAGES`（仅用于 Teacher 采集及纯 Base 探针，**绝不混入 Stage 1 SFT 训练集**）：
    * Coordinator 至少包含 2 个示范：**（1）完整 2-hop 递进拆解**（第 1 委派查桥接实体 → 根据汇报发第 2 委派查最终答案 → `<answer>`）；**（2）首轮汇报缺失后的改写重委派/回溯**；每一轮均带简洁 `<think>...</think>` 且包含预算提示格式。
    * Searcher 至少包含 2 个独立子任务示范：**（1）单搜命中并带 `[Doc ID]` 汇报**；**（2）第 1 搜无关 → 第 2 搜改写关键词 → 余量归 0 按 `[Doc ID]` 汇报或诚实汇报缺失**；每一轮均带简洁 `<think>...</think>`。
  * 对齐 `configs/base_qwen3_8b.yaml` 中 `vllm.max_new_tokens`（建议由 `256` 调整为 `384` 或 `512`，与 Teacher 单轮上限一致）。

#### 2.3 验收门控（Step 2 Pass Criteria）
1. `scripts/smoke_test.py` 升级并通过全部校验：
   * Coordinator 侧 `loss_mask=1` 零泄漏（不含系统提示、原题、汇报、预算提示、原始文档），且每轮以 `<|im_end|>` 结尾；
   * 每条 `SearcherSubTrajectory` 侧 `loss_mask=1` 零泄漏，**且整条上下文中不含原始 `Question` 文本**、无连续 `user` 消息、跨搜索 `[Doc ID]` 连续递增；
   * Mock 覆盖 4 类边界：正常多跳终答、搜空改写回溯、剩余 0 额度正常收尾、剩余 0 额度违规越界硬拦截。
2. `probe_baseline.py --mode mock --limit 12` 与全部 `pytest` 单测通过。

---

### Step 3：Teacher `<think>` 机制实测修复 + 新环境 5 题烟测验收

#### 3.1 目标与边界
* 彻底解决 `Qwen3-235B-A22B` 网关在 `enable_thinking: False` 下 0 次输出 `<think>` 的问题。
* 在 **本地 `wiki18_100w` + 严格 POMDP + 预算状态 + 新 Few-shot** 完整新环境下跑通 `scripts/smoke_gateway.py --limit 5`。

#### 3.2 `<think>` 机制排障路径（实测驱动，禁止盲猜）
1. 先用最小 1 轮网关探针验证 `Qwen3-235B-A22B` 在新 Few-shot（每轮强一致含 `<think>...</think>`）下的实际行为：
   * **情况 A**：在 `enable_thinking: False` + 全程一致 `<think>` Few-shot 下，模型正常输出短 `<think>...</think><action>...</action>` → 最佳方案，零改动直接通过。
   * **情况 B**：网关/Qwen3 模板在 `enable_thinking: False` 时硬屏蔽 `<think>` 文本输出 → 立即评审两个备选（交由指导者与用户拍板）：
     * *备选 B1*：开放协议思考标签或改用非保留标签（如 `<reason>...</reason>`，需先确认 `Qwen3-8B-Base` 分词一致性）避免与 Qwen3 Instruct 内部 `<think>` 模板冲突；
     * *备选 B2*：开启 `enable_thinking: True` 但严控 `max_tokens` 或切换无模板冲突的 Teacher 模型（需核验延迟与长度分布）。

#### 3.3 验收门控（Step 3 Pass Criteria · 进入 Phase 3B 的硬门槛）
在 `outputs/phase3_smoke_v2/` 下跑 5 题分层烟测（覆盖 2/3/4 跳），需同时满足：
1. **协议通过率 = 100%**，无 `backend_error` 与超长截断；
2. **`<think>` 覆盖率 = 100%**（且平均单轮生成 token 处于合理短思考区间，如 `40–180 tokens`，无千字失控）；
3. **最终作答率显著脱离 0%**（预期 ≥ 60%–80%，不再全员撞 `search_limit` 猝死）；
4. **人工抽检 5 题轨迹可见真实多跳拆解**（Coordinator 逐跳派发自包含子任务，Searcher 基于本地 Wiki 有效检索并准确引用 `[Doc ID]`，搜空时能改写或诚实汇报）。

---

## 3. 下游衔接预留（Phase 3B 与 Phase 4 指导备忘）

为防止 Step 1–3 与下游阶段脱节，提前明确两条衔接红线：

1. **Phase 3B（Stage 1 Warmup SFT）前必做**：
   * 在新口径（本地 `wiki18_100w` + 新 `split_d_eval` + 严格 POMDP）下补跑一次纯 `Qwen3-8B-Base` 4 探针，建立可信的 **v2.0 零训练基线**。
   * `collect_sft_raw.py` 采完 `split_a_sft` 1,200 题后，设计 **轨迹质量过滤漏斗**（不仅看 `EM==1.0`，需结合 `answer_score`、多跳拆解完整性、引用忠实度、并按比例保留“首轮搜空→改写回溯→最终答对”的高价值样本）。
   * SFT 数据构造脚本**强制剥离 Teacher Few-shot**，以 0-shot `SYSTEM_PROMPTS` + 预算观察格式重新 Tokenize，并对 Coordinator 轨迹与每条 `SearcherSubTrajectory` 分别构建 `adapter_coord` 与 `adapter_search` 的训练集。
2. **Phase 4（Stage 2 MARL DAPO）直接受益点**：
   * `SearcherSubTrajectory` 天然作为 Searcher 角色的策略更新单元与 `R1`（子任务证据命中/忠实度）计分单元；
   * `R3` 反事实采样只需固定 `sub.delegation_text`，重跑无状态 Searcher $G$ 次即可精确估计单步边际优势；
   * `split_b_rl` 在线采样器增加跳数均衡权重，避免 2-hop 梯度淹没 3/4-hop 协作学习。

---

## 4. 派发 Coding Agent 的协作规范

后续每一步（Step 1 / Step 2 / Step 3）按以下闭环推进：
1. **指导者（本会话）**：结合代码现状给出该步的明确设计约束、禁止触碰红线与测试用例清单；
2. **Coding Agent**：按规格实现并运行离线/本地测试；
3. **指导者审校**：不只看测试绿灯，重点审计**数据统计分布、真实样本轨迹、MDP 边界与研究假设有效性**，确认无结构性隐患后再放行下一步。
