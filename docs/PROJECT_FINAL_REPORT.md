# 多智能体强化学习多跳问答平台（MARL-MultiHopQA）项目总结报告与简历撰写参考

> **项目定位**：面向多跳检索增强问答（Multi-Hop QA）任务的单卡白盒化多智能体强化学习（MARL）研究与训练平台。
> **核心技术栈**：`Qwen3-8B-Base` · 单基座 Multi-LoRA（`r=32, alpha=64`）· `vLLM` 异步推理与热更新 · PyTorch 白盒 DAPO / Dr.GRPO 训练引擎 · `Liger-Kernel` 融合损失 · 本地确定性 `Wiki18-100w` Tantivy BM25 倒排索引。
> **实验硬件**：单张 NVIDIA GeForce RTX 4090（48 GiB 显存）。

---

## 第一部分：项目系统性总结

### 1. 我们构建了什么（全链路体系概览）

本项目围绕多跳问答中**长程规划与底层检索相互耦合、过程信用难以归因**的核心问题，在单卡 48 GiB 显存约束下，从零搭建并验证了一套完整的 **`Stage 1 热启动监督微调（Warmup SFT）→ Stage 2 多智能体在线强化学习（MARL）→ Stage 3 强化学习后拒绝采样微调（Post-RL RFT SFT）`** 三阶段后训练闭环，具体涵盖五个核心模块：

1. **确定性本地检索环境与防泄漏数据切分**
   * 基于 `Wiki18-100w`（21,015,324 个 Wikipedia 文本段落）构建本地 Tantivy BM25 倒排索引，结合英文停用词过滤、Unicode 规范化（NFC/NFD 查询扩展与 NFKC 答案归一），彻底消除公网实时搜索的非平稳性与历史知识时间偏移；
   * 对 `MuSiQue-Ans` 执行去时变题过滤与**归一化答案实体零重叠切分**，构造四份严格隔离的数据集：`split_a_sft`（1,200 题，冷启动采集）、`split_b_rl`（8,000 题，在线 RL 训练，含 3,035 道 3 跳与 731 道 4 跳）、`split_c_rft`（3,000 题，保留 `2,000 / 800 / 200` 2/3/4 跳配额供 Stage 3 拒绝采样）和 `split_d_eval`（200 题，包含 200 个唯一答案实体，2/3/4 跳均衡分布），并引入 `Bamboogle`（122 题）作为域外泛化（OOD）评测集。
2. **严格部分可观测（POMDP）双智能体交互框架**
   * 将多跳问答拆分为 **规划者（Coordinator）** 与 **检索者（Searcher）** 两个独立角色，共享同一 8B 基座模型但各自挂载独立可训练 LoRA 适配器；
   * 强制执行严格信息隔离：Coordinator 掌握全局问题与多跳规划，仅通过 `<delegate>` 下发原子子任务并最终输出 `<answer>`；Searcher **完全看不到全局原题**，每次委派重置为无状态独立子轨迹，仅执行 `<search>` 与带 `[Doc ID]` 证据引用的 `<report>`；
   * 在每轮环境观测中显式注入有限视野剩余预算（每局最多 4 次委派、每子任务最多 2 次检索、全局最多 8 次检索），构成完备的有限视野马尔可夫状态表示。
3. **Stage 1 热启动监督微调与词表止停对齐**
   * 调用 `Qwen3-235B-A22B` 在 `split_a_sft`（1,200 题）上执行轨迹采集，设计包含协议合法性、弃权过滤、证据支撑校验、诚实报空配额上限（$\le 20\%$）的多级过滤漏斗，剥离采集期 Few-Shot 示例并重放为标准 0-shot ChatML 序列（共 3,188 条样本，全部通过角色级 `loss_mask` 零泄漏校验）；
   * 发现并解决了纯预训练基座在冻结 `lm_head` 条件下无法通过 LoRA 习得指令止停词 `<|im_end|>`（Token `151645`）的底层问题，统一改用基座原生文档结束符 `<|endoftext|>`（Token `151643`）作为助手轮次终止符。
4. **单卡白盒多智能体强化学习（MARL）引擎与渐进奖励体系**
   * 自研轻量级白盒 DAPO / Dr.GRPO 训练循环：支持分块词表投影精确计算逐 Token 对数概率与策略熵（与全量 float32 误差 $< 10^{-5}$）、步级单调递增 `lora_int_id` 强制热重载、以及每步强制校验 `vLLM` 与 `PyTorch` 对数概率一致性（实测均差稳定在 `0.013 ~ 0.016`，远低于 `0.05` 警戒线）；
   * 在同一 `PeftModel` 内挂载冻结只读的 Stage 1 SFT LoRA 作为参考策略（仅增约 334 MB 显存），实现精确的 $D_{\text{KL}}(\pi_\theta \| \pi_{\text{SFT}})$ 锚定，避免回退至纯预训练基座导致协议退化；
   * 设计了四级可插拔奖励体系：`R0`（纯团队终局结果分 $0.7\cdot\text{F1}+0.3\cdot\text{EM}$）、`R1`（叠加 Searcher 局部引用溯源与证据忠实度）、`R2`（叠加重复查询/委派与软长度成本惩罚）、`R3`（利用 Searcher 无状态特性，固定上游委派重采 $M=4$ 次估计基线的局部反事实归因），并设置非正常终止与弃权终答全员奖励归零的防作弊门控。
5. **系统化受控消融与三阶段闭环评测**
   * 完成了三轮奖励与动力学演进（Series 1 v1 → v2 → v3）、四组严格单变量 MARL 机制消融（Series 2：`turn` 归一化、交替冻结更新、无 KL 锚点、共享 LoRA），以及两版 Stage 3 Post-RL 拒绝采样微调对照（v1 纯自蒸馏 vs. v2 混合教师与胜局均衡版），并在全量 `MuSiQue`（200 题）与 `Bamboogle` OOD（122 题）上执行多轮独立零温度评测与逐题配对胜负统计。

---

### 2. 取得了哪些核心量化效果

#### 2.1 检索底座与协议启动阶段效果

| 模块 / 阶段 | 核心指标 | 改进前 | 改进后 |
|---|---|---:|---:|
| **本地检索环境**（40 题分层审计） | 实体 Top-5 / 支撑段落 Top-5 召回率 | 在线检索 5 题烟测 `0/5` 命中 | **`67.5%` / `52.5%`**，P95 延迟 **`24.3 ms`** |
| **有限视野预算显式化**（5 题网关烟测） | 最终作答率（`answered_rate`） | `0.0%`（5/5 撞上限终止） | **`100.0%`**（5/5 正常收尾） |
| **止停词对齐**（Stage 1 0-shot 60 题） | 协议错误率 / 止停成功率 | `100.0%`（60/60 打满上限） | **`0.00%`**（755/755 轮精确止停于 `151643`） |
| **Stage 1 Warmup SFT**（对比纯 Base） | 0-shot 协议失败率 / `Pass@8` 探索率 | `91.67%` / `3.33%` | **`0.00%` / `50.0%`**（活跃对比区 `46.67%`） |

#### 2.2 三阶段全流程演进结果（多轮独立全量评测均值，零挑数）

> 说明：因发现多跳检索 Agent 在 `vLLM bf16` 动态合批下存在运行间贪心波动（见第 3.6 节），下表统一汇报**全量 200 题 `MuSiQue`（`split_d_eval`）与全量 122 题 `Bamboogle` OOD 的多次独立评测均值**。

| 阶段 / 模型 | MuSiQue 域内 200 题（历次实测 EM/F1） | **MuSiQue 均测 EM / F1** | **Bamboogle OOD 122 题均测 EM / F1** | 核心表现总结 |
|---|---|---|---|---|
| **Stage 0 · Pure Base**（0-shot） | 协议崩溃率 `91.67%` | 不可用 | 不可用 | 无法完成多轮工具调用与止停 |
| **Stage 1 · Warmup SFT**（235B 教师蒸馏） | `12.5/20.9` · `14.5/22.2` · `15.0/23.6` | **`14.0% / 22.2%`** (3 次) | **`31.56% / 45.36%`** (2 次) | 协议 100% 稳定，弃权率 `10.5%` |
| **Stage 2 · MARL `R0`**（纯团队结果奖） | `15.0/25.0` · `14.5/22.7` | `14.8% / 23.9%` (2 次) | **`33.61% / 45.91%`** (1 次，**OOD 最佳**) | 域外泛化最优（`+2.05 EM`），弃权最低（`1.6%~4.5%`），检索最精简（`4.49` 次） |
| **Stage 2 · MARL `R3`**（反事实信用归因） | `17.0/26.4` · `18.0/26.8` · `15.0/22.2` | **`16.7% / 25.1%`** (3 次，**+2.7 / +2.9**) | `30.74% / 42.37%` (2 次：`28.7%` / `32.8%`) | **域内多跳综合最强**；单次峰值达 `18.0% / 26.8%`，3 跳与 4 跳最高实现 2 倍以上跃升（配对 `+17 胜 / -10 负`） |
| **Stage 3 · Post-RL RFT v1**（纯 8B 自蒸馏） | `12.0/18.4` · `14.5/22.5` | `13.3% / 20.5%` (2 次) | `31.56% / 43.43%` (2 次) | 4 跳塌陷至 `1.5%~3.0%`，作答率跌至 `98.4%~99.5%` |
| **Stage 3 · Post-RL RFT v2**（教师+RL 胜局均衡） | `14.0/22.4` | `14.0% / 22.4%` (1 次) | `30.33% / 42.61%` (1 次) | 4 跳 F1 从 `9.8%` 恢复至 `15.2%`、作答率恢复 `100%`，但仍弱于在线 MARL |

---

### 3. 通过消融与迭代获得的重要科学结论与关键观察现象

#### 结论 1：冻结输出层条件下，纯预训练基座存在指令特殊词的词表几何坍缩
* **观察现象**：首版 Stage 1 SFT 训练损失收敛正常，但 0-shot 推理 60/60 全部生成至 384-token 上限永不停止。
* **根因与证据**：直接检测 `Qwen3-8B-Base` 输出权重矩阵发现，ChatML 对话止停词 `<|im_end|>`（`151645`）未经过后训练分化，其行向量 L2 范数仅 `0.4009`，且与词表中未使用的原始字节 Token（`177..185`）余弦相似度高达 **`1.0000`**；在冻结 `lm_head` 时，LoRA 无论如何调整隐状态都无法在数学上将该词 logit 与竞争词拉开。而原生预训练文档结束符 `<|endoftext|>`（`151643`）范数达 `1.8077` 且方向唯一。切换为 `151643` 后，协议错误率即刻从 `100%` 归零至 `0.00%`。

#### 结论 2：稠密局部奖励塑造 × 标准差归一化 × DAPO 动态采样存在“三方耦合失效”
* **观察现象**：Series 1 v1 中，引入 Searcher 局部引用溯源奖（`R1/R2/R3`）后，DAPO 动态采样跳过率从 `r0_team` 的 `33.5%` 断崖跌至 **`0.8% ~ 2.9%`**，全败更新步（16 条轨迹 `EM=0`）占比暴增 3 倍至 `32.5%~37.5%`，Searcher 的 `KL(SFT)` 暴涨 5 倍至 `0.0172`，策略熵飙升至 `0.58`。
* **机制解释**：局部塑造项使“8 条全错”的无解难题组产生约 `0.03` 的微小组内方差，从而绕过了 DAPO 的零方差跳过门控；紧接着标准 GRPO 的 `/ std` 归一化将这 `0.03` 的词面引用噪声放大 30 倍成满额梯度，迫使 Searcher 在大量错题上追逐局部表面特征（Reward Hacking）。
* **验证效果**：改为**终局结果门控动态采样**（强制要求组内终局 EM 存在正负对比或团队分极差 $\ge 0.35$）+ **Dr.GRPO 优势中心化**（移除 `/ std`）后，跳过率恢复至 `48%~52%`，全败步降至 `0/30`，双角色 KL 漂移比从 `3:1` 失衡收敛至 `1.08:1`，Searcher 熵膨胀彻底消除。

#### 结论 3：多跳检索问答中的“负长度-奖励相关性”导致 `token-level` 损失退化为反向遗忘
* **观察现象**：在 Series 1 v2 治愈熵爆后，深入分段复盘 90 步训练日志发现：三组实验仍一致表现出**训练 EM 单调下滑（`0.33 → 0.26`）、无解率上升（`0.42 → 0.50`）、双角色策略熵单调上升、检索轮次单调变长**；且 90 步中有 **70 步（78%）的策略目标 `loss > 0`**（`mean_loss = +0.0115 ~ +0.0151`，是 KL 项的 700 倍）。
* **数学机制与三级消融实证**：
  * 与单轮数学推理（答对推理链通常更长，$\text{Cov}(T, R) > 0$）恰好相反，支持提前交卷的多跳问答呈现**显著负长度相关性（$\text{Cov}(T, R) < 0$）**——实测 1,200 条轨迹中，答对局均值 `535.7` tokens（`3.91` 次检索），答错局撞满预算达 `652.1` tokens（`4.84` 次检索，高跳难例达 1.5~2 倍）。
  * 在 `token-level` 累加下，任意胜败比的组内总加权优势 $\sum_{i=1}^G T_i (R_i - \bar{R}) = G \cdot \text{Cov}(T, R) < 0$ 恒为负值，把 on-policy RL 异化为缓慢的交叉熵梯度上升（反向遗忘）。
  * 我们通过对比三种归一化粒度，给出了清晰的三级定量证据链：

| 归一化方式 | `mean_loss`（理论零偏置应 $\approx 0$） | 训练稳定性与全量 200 题表现 | 机制归因 |
|---|---:|---|---|
| **`token-level`**（v2 `r3_v2`） | **`+0.01441`**（77% 步为正） | 训练 EM 持续下滑，30 步无净增益 | 同时受“单轮长度差”与“委派/轮次数差”双重负偏置 |
| **`turn-level`**（Series 2 `h1_turn_v3`） | **`+0.00656`**（正好居中） | `@s20` 冲高 `18.0%` 后 `@s30` 骤跌至 `14.0%`（4 跳跌回 `4.5%`） | 消除了单轮内长短偏置，但残余“失败局轮次更多”的负偏置 |
| **`episode-level`**（v3 `r3_v3`） | **`+0.00004`**（下降 >300 倍） | 首次实现持续爬坡（`16.0→16.5→17.0%`），3 次独立均测 `16.7% / 25.1%` | Coordinator 局内均权 + Searcher 按子任务数 $1/K_i$ 均权，数学上彻底消除负偏置 |

#### 结论 4：Series 2 经典 MARL 机制对照结论（基于 `r3_v3` 单变量受控消融）

| 机制消融组（各 30 步，全量 200 题评估） | 对照变量 | `@ s30` Eval200 (EM/F1) | 核心结论 |
|---|---|---:|---|
| **`r3_v3`（基准）** | `episode + sync + kl=0.01 + Multi-LoRA` | **`17.0% / 26.4%`** | 综合最高、三档跳数最均衡 |
| **`h1_turn_v3`** | `loss_norm: turn` | `14.0% / 22.2%` | 残余轮次负偏置导致后期回落（`-3.0 EM / -4.2 F1`） |
| **`h2_alternating_v3`** | `alternating`（每 5 步交替冻结） | `15.0% / 21.2%` | 稳定性好但单角色更新步减半；在 `Dr.GRPO + episode + R3` 已稳住非平稳性后，`sync` 样本效率明显占优 |
| **`h3_no_kl_v3`** | `kl_beta: 0.0`（移除 SFT 锚点） | `15.0% / 23.1%` | 消除负偏置后无 KL 虽不崩溃，但 Coordinator 熵漂至全场最高（`0.367`），证明轻度 SFT 锚点仍提供稳定增益 |
| **`h4_shared_lora_v3`** | `adapter_mode: shared`（单共享 LoRA） | **`11.0% / 20.3%`** | **全场唯一单调退化且低于 SFT 的组**（`search_kl` 飙至 `0.249`、重复查询率 `10.7%`、作答率跌至 `98.5%`），以 `-6.0 EM / -6.1 F1` 的差距坐实了严格 POMDP 下 **Multi-LoRA 角色分治对抗梯度冲突的必要性** |

#### 结论 5：反事实过程归因（`R3`）与纯团队结果奖（`R0`）呈现“域内深跳专精 vs. 域外泛化”权衡
* 在消除动态采样相撞与负长度偏置后，`R3` 通过 `cf_weight * mean(baseline)` 向 Coordinator 提供“子任务可检索性”的低方差因果反馈，同时以减去基线降低 Searcher 梯度方差，在域内复杂多跳 `MuSiQue` 上均测领先 `R0`（`16.7% / 25.1%` vs. `14.8% / 23.9%`），3/4 跳提升尤为明显；
* 但在域外 `Bamboogle`（以 2 跳通用常识推理为主）上，不含领域规则塑造的简洁结果奖 `R0` 泛化最优（`33.61% EM`，检索步数最少 `4.49`）。

#### 结论 6：正样本自蒸馏（Stage 3 RFT SFT）的实证局限与多跳 Agent 贪心评测方差
* **RFT vs. 在线 RL**：朴素纯 8B 自蒸馏（v1）因 Searcher 混入 `77.7%` 失败局子轨迹、Coordinator 4 跳萎缩至 `5.8%` 且丢失 235B 教师强推理数据并过拟合，导致域内退化至 `13.3%`；修复数据纯度与跳数均衡后（v2）成功救回 4 跳 F1（`9.8% → 15.2%`）与 `100%` 作答率，但仍落后于在线 `stage2_marl_r3`（`14.0%` vs. `16.7%`），实证表明**纯正样本最大似然微调缺少在线 RL 对错误路径的负样本对比梯度**。
* **多跳检索 Agent 贪心评测蝴蝶方差**：在 `vLLM bf16` 异步连续合批下，即使固定 `temperature = 0.0` 与确定性 BM25，微批浮点累加顺序差异偶发翻转第 1 轮边界查询词，经多跳检索级联放大后仍产生 `±1.5% ~ 2.5%` 的运行间波动；这要求多跳 Agent 评测必须采用**多次独立全量评测均值 + 同进程配对胜负**以保证结论可靠性。

---

## 第二部分：可直接写入简历的项目经历

> 以下提供 **3 个版本**（均采用标准技术表述、数据完全真实可核验、无行业黑话），你可根据投递岗位侧重直接选用或微调。

### 版本 A：算法研究 / RLHF / Agentic RL 方向（详版，推荐主推）

**基于多智能体强化学习（MARL）的多跳检索问答后训练平台** ｜ *独立架构设计与核心研发*
* **技术栈**：PyTorch · vLLM · PEFT（Multi-LoRA）· Liger-Kernel · Tantivy BM25 · Qwen3-8B-Base

* **严格 POMDP 双智能体与三阶段后训练闭环**：在单卡 48GB GPU 上自研白盒化多智能体后训练平台，将多跳问答解耦为规划者（Coordinator）与无状态检索者（Searcher）并基于单基座 Multi-LoRA 实现角色分治；构建本地 `Wiki18-100w`（2,100 万段）确定性 BM25 索引（P95 `24.3 ms`，Top-5 实体召回 `67.5%`）及实体零重叠四切分数据集，完整跑通 `Warmup SFT → 在线 MARL（DAPO/Dr.GRPO）→ Post-RL RFT SFT` 全流程。
* **预训练词表对齐与交互协议稳定化**：定位并解决纯预训练基座在冻结输出层下因 `<|im_end|>` 向量范数坍缩且与未用字节 Token 共线（余弦相似度 `1.0000`）导致的 LoRA 无法止停问题，切换为原生 EOS（`151643`）并在观测状态显式注入有限视野预算，将 0-shot 协议错误率与撞限率从 `100%` 降至 **`0.00%`**，`Pass@8` 探索率从纯基座的 `3.33%` 提升至 **`50.0%`**。
* **MARL 动力学诊断与两项关键算法改进**：
  1. 发现稠密局部塑造奖励会令全错组绕过 DAPO 动态采样（跳过率从 `33.5%` 跌至 `0.8%`）并被标准差归一化放大噪声引发 Searcher 熵膨胀；提出**终局结果门控动态采样 + Dr.GRPO 去标准差中心化**，将跳过率恢复至 `~50%`、双角色 KL 漂移比收敛至 `1.08:1`；
  2. 数学证明并实证了多跳问答中“失败轨迹更长（$\text{Cov}(T,R)<0$）”导致 `token-level` 损失在 78% 更新步中产生净负梯度反向遗忘的问题；设计**局级等权归一化（`episode-level`）**，将系统性正偏置均值从 `+0.0144` 降至 `+0.00004`，并给出 `token (+0.0144) → turn (+0.0066) → episode (+0.00004)` 的三级对照实证。
* **反事实信用分配与系统化受控消融**：利用 Searcher 无状态特性实现固定上游委派的局部反事实基线归因（`R3`），配合冻结 Stage 1 SFT LoRA 精确 KL 锚定，在全量 200 题 `MuSiQue` 多轮独立均测中取得 **`16.7% EM / 25.1% F1`**（相对 SFT 基线 `14.0% / 22.2%` 提升 **`+2.7 EM / +2.9 F1`**，单次峰值 `18.0% / 26.8%`），并在 `Bamboogle` OOD 上验证了纯结果奖 `R0`（`33.6% EM`）相对 `R3` 的域外泛化权衡；完成归一化粒度、交替更新、KL 锚点与共享 LoRA（`-6.0 EM` 梯度冲突）四组机制消融，以及 Post-RL RFT SFT 对比在线 RL 的实证分析。

---

### 版本 B：大模型应用 / Agent 算法与工程复合方向（精简版，4 条高密度要点）

**单卡白盒化多智能体强化学习（MARL）多跳问答系统** ｜ *项目负责人 / 核心研发*

* **系统与环境架构**：基于 `Qwen3-8B-Base`、Multi-LoRA 与 `vLLM` 搭建单卡 48GB 轻量级多智能体强化学习训练与评测平台；采用严格 POMDP 规划-检索双角色隔离与有限视野预算显式建模，自建 2,100 万段本地 Wikipedia BM25 索引（P95 `24.3 ms`）及实体零重叠数据集，实现高吞吐、零时间漂移的离线 RL 闭环。
* **冷启动对齐与白盒训练引擎**：通过原生 EOS 止停对齐与多级 0-shot 数据过滤漏斗，完成 Stage 1 双角色 LoRA 热启动（协议错误率 `0.00%`，`Pass@8 = 50.0%`）；自研支持分块精确对数概率/策略熵计算、步级 LoRA 热更新、`vLLM/PyTorch` 概率一致性门控（误差 `< 0.017`）与零释放常驻显存管理的 DAPO/Dr.GRPO 训练引擎。
* **奖励设计与 RL 稳定性调优**：构建 `R0 → R3` 渐进式多智能体奖励体系（含局部引用溯源与无状态子任务反事实归因）；先后定位并解决“稠密塑造绕过动态采样”与“多跳失败轨迹偏长引发 `token-level` 负梯度遗忘”两类核心 RL 动力学缺陷，引入终局门控、Dr.GRPO 与局级等权归一化（`episode-level`）。
* **定量提升与消融沉淀**：在全量 200 题 `MuSiQue` 多轮独立评测中，反事实 MARL（`R3`）相对 SFT 基线提升 **`+2.7 EM / +2.9 F1`**（`14.0%/22.2% → 16.7%/25.1%`，峰值 `18.0%/26.8%`），纯团队奖（`R0`）在域外 `Bamboogle` 达到 **`33.6% EM`**（`+2.0 EM`）；通过受控消融定量验证了 Multi-LoRA 角色分治（领先共享 LoRA `+6.0 EM`）、同步更新效率及在线 RL 对比正样本 RFT 蒸馏的优势。

---

### 版本 C：英文简历标准版（English Resume Version）

**White-Box Multi-Agent Reinforcement Learning (MARL) Platform for Multi-Hop QA** | *Lead Designer & Developer*
*Stack: PyTorch, vLLM, PEFT (Multi-LoRA), Liger-Kernel, Tantivy BM25, Qwen3-8B-Base*

* **End-to-End Post-Training Pipeline & Strict POMDP Architecture**: Architected a single-GPU (48GB) white-box MARL framework decoupling multi-hop QA into a global Planner (Coordinator) and a stateless Retriever (Searcher) via shared-backbone Multi-LoRA adapters. Built a deterministic 21M-passage local Wikipedia BM25 index (P95 `24.3 ms`, Top-5 entity recall `67.5%`) and entity-disjoint dataset splits (`MuSiQue-Ans` + `Bamboogle` OOD) across a full `Warmup SFT → Online MARL → Post-RL RFT SFT` pipeline.
* **Pre-Training Vocabulary Alignment & Cold-Start SFT**: Diagnosed zero-shot non-termination under frozen-`lm_head` LoRA to geometric collapse of `<|im_end|>` (L2 norm `0.40`, cosine `1.0000` with unused byte tokens); switched turn-stop supervision to native EOS (`151643`) and injected explicit finite-horizon step budgets into observations, reducing protocol and budget-limit errors from `100%` to **`0.00%`** and lifting `Pass@8` from `3.33%` to **`50.0%`**.
* **RL Dynamics Diagnostics & Algorithmic Fixes**: Identified and resolved two failure modes in multi-hop agentic RL: (1) dense local shaping bypassing DAPO dynamic sampling (`skip_rate` drop `33.5% → 0.8%`) and getting amplified by `/ std` normalization—fixed via **outcome-gated dynamic sampling + Dr.GRPO centering**; (2) negative length-reward covariance ($\text{Cov}(T, R) < 0$, failed episodes running 22%–100% longer) causing `token-level` loss to yield net-negative gradients on 78% of steps—fixed via **episode-level normalization**, reducing systematic loss bias from `+0.0144` to `+0.00004`.
* **Counterfactual Credit Assignment & Controlled Ablations**: Implemented stateless subtask counterfactual attribution (`R3`) with frozen Stage-1 SFT LoRA KL anchoring (`vLLM`/`PyTorch` logprob parity `< 0.017`). Improved 200-question `MuSiQue` multi-run mean from `14.0% EM / 22.2% F1` (SFT) to **`16.7% EM / 25.1% F1`** (peak `18.0% / 26.8%`), while pure outcome RL (`R0`) achieved the highest `Bamboogle` OOD accuracy (**`33.6% EM`**). Validated Multi-LoRA specialization (`+6.0 EM` over Shared-LoRA), sync vs. alternating updates, KL anchoring, and online MARL vs. positive-only RFT SFT.

---

### 版本 D：前沿实验室（Google DeepMind / OpenAI 等）RLHF / Post-Training 岗位专精版

> **撰写原则**：前沿实验室的 Post-Training / RLHF 招聘团队对“套用开源框架跑通流程”无感，最看重三件事：**第一性原理诊断 RL 训练失效的能力、推理/训练数值一致性与评测严谨度、以及用受控消融产出反直觉科学结论（包括有价值的负结果）的能力**。以下提供可直接放进一页英文 CV 的标准版与对应中文版。

#### 英文版（1-Page Technical CV Standard — Google DeepMind / OpenAI / Anthropic Style）

**White-Box Multi-Agent RL Post-Training for Multi-Hop Retrieval QA (`Qwen3-8B-Base`)** | *Lead Researcher & Engineer*
*PyTorch, vLLM, PEFT (Multi-LoRA), Liger-Kernel, Tantivy BM25 — Single 48GB GPU*

* **Multi-Agent Post-Training Engine & Numerical Parity**: Built an end-to-end single-GPU post-training stack (`Warmup SFT → Online DAPO/Dr.GRPO → Post-RL RFT`) decoupling multi-hop QA into a global Planner and a stateless Retriever under strict POMDP isolation (deterministic 21M-passage Wikipedia BM25, entity-disjoint splits). Engineered chunked exact log-probability/entropy computation (`< 1e-5` vs. full float32), frozen SFT-LoRA KL reference anchoring, and per-step `vLLM`/`PyTorch` log-probability parity gating (mean $|\Delta \log p| \in [0.013, 0.016]$).
* **Eliminated Negative Length-Bias Unlearning in Agentic RL**: Diagnosed monotonic training-EM decay and entropy inflation to negative length-reward covariance ($\text{Cov}(T, R) < 0$, failed episodes running 22%–100% longer than early-stopping wins), which caused `token-level` loss to apply net-negative gradients on 78% of steps (`mean_loss = +0.0144`). Formulated equal-episode / per-subtask normalization (`episode-level`), reducing bias by >300× (`+0.00004`) and empirically establishing the monotonic progression `token (+0.0144) → turn (+0.0066) → episode (+0.00004)`.
* **Resolved Dense-Shaping × Dynamic-Sampling Failure & Counterfactual Credit**: Identified that dense local shaping broke DAPO zero-variance filtering (`skip_rate` collapsed `33.5% → 0.8%`) and interacted with `/ std` normalization to amplify lexical noise 30×; resolved via outcome-gated dynamic sampling + Dr.GRPO centering (`skip_rate` restored to `~50%`, role KL ratio `1.08:1`). Added stateless subtask counterfactual attribution (`R3`), raising 200-question `MuSiQue` multi-run mean from `14.0% EM / 22.2% F1` (SFT) to **`16.7% EM / 25.1% F1`** (peak `18.0% / 26.8%`), while pure outcome RL (`R0`) generalized best OOD on `Bamboogle` (**`33.6% EM`** vs. `31.6%` SFT).
* **Pre-Training Geometry, Mechanism Ablations & Evaluation Rigor**: Traced frozen-`lm_head` LoRA non-termination (`100%` error) to geometric collapse of `<|im_end|>` (L2 norm `0.40`, cosine `1.0000` with unused byte tokens) and fixed via native EOS (`151643`, protocol error `0.00%`, `Pass@8: 3.3% → 50.0%`). Quantified Multi-LoRA specialization (`+6.0 EM` over Shared-LoRA gradient interference), sync vs. alternating schedules, online RL negative contrast vs. positive-only RFT SFT (`16.7%` vs. `14.0%`), and `bf16` continuous-batching greedy variance (`±1.5–2.5%`) in multi-turn tool use.

#### 中文版（对应前沿 Post-Training / RLHF 研究工程岗）

**基于白盒多智能体强化学习（MARL）的多跳检索问答后训练研究（`Qwen3-8B-Base`）** ｜ *独立架构设计与研究研发*

* **白盒后训练引擎与数值一致性保障**：在单卡 48GB GPU 上自研 `Warmup SFT → 在线 MARL（DAPO/Dr.GRPO）→ Post-RL RFT` 全链路后训练栈，以严格 POMDP + 单基座 Multi-LoRA 解耦规划者与无状态检索者（2,100 万段本地确定性 BM25、实体零重叠切分）；实现分块精确对数概率/策略熵计算（与全量 float32 误差 `< 1e-5`）、冻结 SFT-LoRA 精确 KL 锚定，以及步级 `vLLM/PyTorch` 概率一致性门控（$|\Delta \log p| \in [0.013, 0.016]$）。
* **定位并消除 Agentic RL 中的负长度偏置反向遗忘**：将在线 RL 后期训练 EM 下滑与熵膨胀归因于多跳早停任务特有的负长度-奖励协方差（$\text{Cov}(T,R)<0$，失败轨迹比成功局长 22%–100%），导致 `token-level` 损失在 78% 更新步中产生净负梯度（`mean_loss = +0.0144`）；提出局级等权/子任务平均归一化（`episode-level`），将系统性偏置降低 300 倍以上（`+0.00004`），并给出 `token (+0.0144) → turn (+0.0066) → episode (+0.00004)` 的三级实证曲线。
* **解决稠密塑造与动态采样耦合失效及反事实归因**：发现稠密局部塑造令全错组绕过 DAPO 动态采样（跳过率从 `33.5%` 跌至 `0.8%`）并被 `/ std` 放大 30 倍触发 Searcher 熵爆；通过终局结果门控 + Dr.GRPO 中心化彻底治愈（跳过率恢复至 `~50%`，双角色 KL 比 `1.08:1`）。引入无状态子任务反事实归因（`R3`），在全量 200 题 `MuSiQue` 多轮独立均测中相对 SFT 基线提升 **`+2.7 EM / +2.9 F1`**（`14.0%/22.2% → 16.7%/25.1%`，峰值 `18.0%/26.8%`），同时揭示了纯结果奖 `R0` 在 `Bamboogle` OOD 上更优（`33.6%` vs `31.6%`）的域内专精与域外泛化权衡。
* **词表几何对齐、受控机制消融与评测方法论**：定位冻结 `lm_head` 下 LoRA 无法止停源于纯预训练基座 `<|im_end|>` 行向量几何坍缩（范数 `0.40`，与未用字节词余弦 `1.0000`），切换原生 EOS（`151643`）将协议错误率从 `100%` 降至 `0.00%`（`Pass@8` 由 `3.3%` 升至 `50.0%`）；完成 Multi-LoRA 对比共享 LoRA（`+6.0 EM` 抑制梯度冲突）、同步/交替更新、在线 RL 对比纯正样本 RFT SFT（`16.7%` vs `14.0%`）等消融，并量化了多跳工具调用在 `vLLM bf16` 连续合批下的贪心评测波动（`±1.5–2.5%`）。

---

### 简历数字防拷打自查提示（面试准备要点）

1. **坦诚区分“单次峰值”与“多轮均测”**：简历里优先报 **多轮均测（`14.0% → 16.7% EM`）** 并可附注单次峰值 `18.0%`，若面试官追问为什么报多轮均测，直接引出你发现的 **vLLM `bf16` 连续合批多跳蝴蝶方差**——这会极大拉高面试官对你工程严谨度与科研素养的评价。
2. **主动把 Stage 3 RFT 的负结果讲成加分项**：不要回避 Stage 3 RFT 没有打过 Stage 2 MARL；讲清楚“v1 退化 → 定位 77.7% 失败局 Searcher 污染与 4 跳偏斜 → v2 清洗均衡救回 4 跳 F1 → 得出正样本蒸馏缺乏负对比梯度的本质结论”，这比单调宣称“每个模块都涨点”可信度高得多。
3. **随身对照复盘手册**：技术深挖细节与完整量化佐证全部沉淀在 [POSTMORTEM_AND_LESSONS.md](file:///home/yanluo/code/Agent/Agentic-RL/docs/POSTMORTEM_AND_LESSONS.md)，面试前可按 Q1–Q8 逐题演练。
