# Phase 4 · Stage 2 MARL (DAPO) 与 Stage 3 Post-RL SFT 顶层设计方案（`PLAN_PHASE4_MARL.md`）

> **起点基线**：`0.4.0`（`a3efa03`），Stage 1 Warmup SFT 双角色 LoRA 已落盘（`outputs/checkpoints/stage1_sft_v2_eos/adapter_{coord,search}`），0-shot 验收达标：协议报错 `0.0%`、撞限 `0.0%`、G2 EM `18.33%` / F1 `26.94%`、`Pass@8 = 50.0%`、有效梯度区 `1<=k<=7 = 46.67%`。
> **硬件红线**：单卡 RTX 4090（48 GiB VRAM，峰值严格 `< 42 GiB`）；宿主机 118 GiB 可用 RAM + 32 核 CPU；本地 `wiki18_100w` Tantivy BM25 零显存、P95 延迟 `24.3 ms`。

---

## 0. Phase 4 进度看板

- [ ] **Phase 4A · 渐进奖励模块（`rewards/base.py`, `rewards/multihop_rewards.py`）与离线防 Hack 审计**
- [ ] **Phase 4B · 单卡 48GB 白盒 DAPO 训练引擎（`configs/dapo_marl.yaml`, `train/run_dapo_marl.py`）与 10-step `R0` 显存/数值烟测**
- [ ] **Phase 4C · 受控 MARL 消融矩阵（`R0 → R1 → R2 → R3` + 超参动力学对照）**
- [ ] **Phase 4D · Stage 3 Post-RL 拒绝采样 SFT（`split_c_rft`）与三阶段全流程总结**

---

## 1. Phase 4 核心架构思辨（4 个必须在写代码前拍板的底层问题）

### 1.1 关键理论修正：KL 参考策略必须锚定 Stage 1 SFT，而非 `disable_adapter()` 纯 Base（ADR-9）
* **原规格盲区**：早期设计提出用 `disable_adapter()` 做零显存 KL 参考策略。
* **思辨结论**：`disable_adapter()` 退回到的是**纯 `Qwen3-8B-Base`**（0-shot 协议崩溃、不认识 `<reason>` 与 `<delegate>`）。若把 Stage 2 策略向纯 Base 拉回，KL 惩罚会直接把模型拉向协议退化！
* **修正方案**：在同一个 `PeftModel` 实例内，额外挂载一份**冻结只读的 Stage 1 SFT LoRA** 命名为 `"sft_ref"`（仅占 **~334 MB 显存**，仍共享同一份 15.6 GiB 基座，零额外 Base 显存开销）。计算 KL 时切换 `model.set_adapter("sft_ref")` 跑 `torch.no_grad()` 前向，再切回训练 Adapter——实现**精确的 $\text{KL}(\pi_\theta \| \pi_{\text{SFT}})$ 锚定**。

### 1.2 单卡 48GB 显存常驻架构、动态底线与单进程多实验串跑（ADR-7 延续）
* **双态显存常驻账（经 4090 实测标定，全程维持 `36.5–40.5 GiB` 水位、严格 `< 42.0 GiB`）**：
  * **PyTorch 训练基座永久常驻 CUDA**：`Qwen3-8B-Base`（15.6 GiB）+ 双角色训练 LoRA + 冻结 `"sft_ref"` LoRA + AdamW 状态合计 **`~17.6 GiB`**，整个训练周期绝不卸载到 CPU。
  * **Rollout / Eval 期（vLLM 唤醒）**：共驻 `vLLM` 设为 **`vllm_gpu_memory_utilization=0.42`、`rollout_concurrency=8`**（约 `20.0 GiB` 权重/KV Cache + `~2.4 GiB` Punica LoRA 上下文），总水位 **`~40.0 GiB`**（无需额外占位，已高于目标底线）。
  * **Train 期（vLLM 休眠）**：`await vllm.sleep(level=1)` 后，按动态底线 **`target_vram_floor_gib: 36.5`** 自动计算差额 $\max(0,\; 36.5 - \text{current\_used})$（约 `~18 GiB`）并申请临时占位张量（安全帽封顶于 `limit - 2.5 GiB`），叠加 `~3.0 GiB` 反传峰值后总水位稳在 **`36.5–39.5 GiB`**，反传结束释放占位张量并在下一毫秒 `wake_up()`（实测 `0.71s`）。
  * **跨实验零空窗串跑（`--runs`）**：`run_dapo_marl.py` 支持单进程多实验队列（`--runs r0.yaml:out_r0 r1.yaml:out_r1 ...`），实验间不退出进程、不释放 PyTorch/vLLM 引擎，直接调用 `adapters.reset_from_reference()` 原地从冻结 `"sft_ref_*"` 重置可训练 LoRA 权重并递增 `lora_int_id`，彻底消除跨实验显存归零空窗；`run_sft.py` 同步支持 `--vram-floor-gib 36.5`。
* **vLLM Multi-LoRA 热重载陷阱拦截**：
  * `vLLM 0.10.1.1` 会按 `lora_int_id` 缓存已加载的 LoRA 权重；如果原地覆盖磁盘文件并复用旧 `lora_int_id`，vLLM 会静默使用旧权重导致 RL 假训练！
  * **硬约束**：每完成 1 步 DAPO 参数更新，将最新 `adapter_coord` / `adapter_search` 导出到步数隔离目录（如 `step_0001/`，定期清理旧步数目录），并向 `LoRARequest` 传入**单调递增的 `lora_int_id`**（如 `coord: 2*step+1`, `search: 2*step+2`），确保每次 Rollout 100% 采样自最新策略。
* **零 `[B, L, 151k]` Logits 物化的分块 Logprob + Entropy 计算**：
  * 复用 `run_sft.py` 的无头解码器路径：先取 `hidden[:, :-1, :][supervised]`（每局仅 ~150–600 个助手 Token），再按 `chunk_size=128` 分块做 `F.linear(chunk, lm_head_weight)`（每块仅 ~77 MB float32），同时精确算出：
    1. 当前策略逐 Token `new_logprobs`（用于 DAPO 重要性采样比值 $r_t = \exp(\log \pi_\theta - \log \pi_{\text{old}})$）；
    2. 当前策略逐 Token **精确策略熵 $H(\pi_\theta(\cdot \mid s_t))$**（实时监控熵塌缩）。
  * **数值一致性门控**：每步记录 `mean(|new_logprob - vllm_old_logprob|)`；若步初差异超过 `0.1`，立即报警拦截（可捕获分词错位、shift-by-1 错位或 vLLM LoRA 缓存未刷新等静默 Bug）。

### 1.3 严格 POMDP 下的多智能体 DAPO 目标函数与可配置消融轴
给定每道题 $q$ 采样 $G=8$ 局 $\{e_1, \dots, e_G\}$，每局天然包含 **1 条 Coordinator 轨迹**与 **$K_g \in [0, 4]$ 条独立 `SearcherSubTrajectory`**（已通过 `151643` 止停词与在线 `loss_mask` 严格对齐）：

* **组内优势与动态采样过滤（Dynamic Sampling）**：
  * 对同一题目组内 $G$ 局的奖励做标准化 $A_g = (R_g - \mu_G) / (\sigma_G + \epsilon)$；
  * 若组内奖励方差 $\sigma_G < 10^{-6}$（全对或全错无梯度信号），直接过滤并重采新题（设 `max_resample_factor = 3` 防死循环，并持续记录 `zero_var_skip_rate`）。
* **非对称裁剪（Clip-Higher）**：`eps_low = 0.20`，`eps_high = 0.28`，放宽低概率探索动作（如新查询改写、跨跳回溯）的上行更新空间。
* **4 组可一键切换的超参动力学对照轴**：
  1. `loss_norm: token | turn`：
     * `token`：按批次所有监督 Token 均匀归一（标准 DAPO）；
     * `turn`：先按 `turn_spans` 对每轮内部求均值，再跨轮平均（让 15-token 的 `<search>`/`<answer>` 与 80-token 的 `<reason>` 权重平等）。
  2. `adapter_mode: multi | shared`：`Multi-LoRA`（独立 `adapter_coord` / `adapter_search`）vs. `Shared-LoRA`（单套共享 LoRA 同时吃两角色梯度）。
  3. `update_schedule: sync | alternating`：每步双角色同步更新 vs. 交替冻结（每 $M$ 步冻结一个角色更新另一个，检验非平稳性抑制效果）。
  4. `kl_beta: 0.0 | 0.01`：无 KL vs. 轻度锚定 Stage 1 SFT（`"sft_ref"`）。
* **跳数均衡采样器（Hop-Balanced Batch Sampler）**：`split_b_rl`（8,000 题，含 3,231 道 2 跳 / 3,035 道 3 跳 / 731 道 4 跳）在训练期按配置比例（如 `2:3:4 跳 = 4:4:2` 或 `1:1:1`）均衡抽样，避免 4-hop 稀缺样本被淹没。

### 1.4 渐进式奖励阶梯（`R0 → R1 → R2 → R3`）与防 Reward Hacking 红线

**全局防 Hacking 红线**：
1. 任何非 `answered` 终止（`protocol_error`、`delegation_limit`、`search_limit`、`backend_error`）或 Coordinator 弃权终答（`Unknown / Insufficient`），**全队与局部塑造分一律归零**，严禁 Agent 靠“刷局部格式分 + 撞上限弃权”套利；
2. 局部塑造权重严格有界且远小于终局结果分（$\lambda_S \le 0.25, \lambda_C \le 0.15 \ll 1.0$），确保团队多跳答对永远是第一驱动力。

| 阶梯 | 奖励组成与数学定义 | 解决的 MARL 核心病理 |
|---|---|---|
| **`R0`** | 纯团队结果分：$R_{\text{team}}(e) = 0.7 \cdot \text{F1}(\hat{y}, Y) + 0.3 \cdot \text{EM}(\hat{y}, Y)$，Coordinator 与全部 Searcher 子轨迹共享同一 $R_{\text{team}}$ | 基线对照组；预期可观测到“好员工被错杀”与局部信用模糊 |
| **`R1`** | `R0` + **角色局部信用塑造**：<br>• **Searcher 子轨迹 $k$**：$R_S^{(k)} = R_{\text{team}} + \lambda_S \cdot s_{\text{ground}}^{(k)}$，其中 $s_{\text{ground}}^{(k)} \in [0, 1]$ 核验汇报中的 `[Doc ID]` 引用真实存在、与对应文档片段有实质词面支撑，且在文档命中答案/有效信息时准确提取（幻觉引用或夹带外部常识记 `0`）；<br>• **Coordinator**：$R_C = R_{\text{team}} + \lambda_C \cdot c_{\text{align}}$，核验终答受 Searcher 汇报支撑（防盲猜）且委派聚焦自包含。 | 缓解“好员工被错杀”（Probe 3 已观测到 `searcher_extract_miss` 与 `coordinator_credit_mismatch`） |
| **`R2`** | `R1` + **效率与防死循环惩罚**：<br>• Searcher 同子任务内重复/高相似 Query（Jaccard $\ge 0.85$）扣 `0.10`；<br>• Coordinator 连续重复相似委派扣 `0.10`；<br>• 单轮软超长惩罚（超过 `220 tokens` 起线性软扣分至 `384` 上限，最高扣 `0.10`）。 | 抑制“死循环通信”与 `<reason>` 冗余膨胀 |
| **`R3`** | `R2` + **无状态子任务反事实边际优势（Counterfactual Attribution）**：<br>• 利用 ADR-3 Searcher 按委派无状态特性，对活跃组（`1<=k<=7`）中按概率 `cf_prob=0.25` 抽中的委派 $d_k$，**固定上游委派文本 $d_k$**，独立重采 $M=4$ 次无状态 Searcher 算出局部均值基线 $\bar{r}_S(d_k)$；<br>• Searcher 边际优势剥离上游委派难易度偏差（$r_S^{(k)} - \bar{r}_S(d_k)$），同时把 $\bar{r}_S(d_k)$ 反馈为 Coordinator 该步委派质量的因果评分。 | 剥离上下游耦合，实现真正的单角色因果信用分配，且仅增 ~30% Rollout 开销 |

---

## 2. 分阶段实施与验收门控

### Phase 4A：奖励引擎与离线审计（无 GPU，先交 Coding Agent 实现）
* **交付物**：
  * `rewards/base.py`：统一奖励组合器 `RewardConfig` / `RewardComposer`，支持 `stage in {"R0", "R1", "R2", "R3"}` 热插拔，输出 `(coord_reward, list[searcher_sub_reward], breakdown_dict)`；
  * `rewards/multihop_rewards.py`：实现 `R0` 团队分、`R1` `[Doc ID]` 引用忠实度与证据支撑度、`R2` 重复查询/委派与软超长惩罚、`R3` 反事实边际优势合成接口；
  * `tests/test_rewards.py`：全覆盖正常得分、协议违规归零、幻觉引用拦截、重复查询惩罚、反事实基线剥离。
* **验收门控**：
  1. `pytest -q` 全过；
  2. 用已有 `outputs/phase3_raw_v2/qwen3_235b_512_raw.jsonl` 与 `outputs/phase3_sft_v2_eos_probes/failure_audit.jsonl` 做一次离线分布审计，确认 `R0/R1/R2` 在“正确闭环 / 幻觉作弊 / 诚实搜空 / 重复死循环”四类样本上的分数排序严格符合直觉、无 Reward Hacking 漏洞。

### Phase 4B：白盒单卡 DAPO 主循环 + 10-Step `R0` GPU 烟测
* **交付物**：
  * `configs/dapo_marl.yaml`：集中管理组大小 `G=8`、批次题量、动态采样上限、`eps_low/eps_high`、`kl_beta`、`loss_norm`、`adapter_mode`、`update_schedule`、`reward_stage`、学习率与 checkpoint 周期；
  * `train/run_dapo_marl.py`：完整白盒循环（`vLLM Rollout → Reward & Group Advantage → vLLM Sleep → PyTorch Chunked-Logprob DAPO Update → Step-Versioned LoRA Export → vLLM Wake Up`），内置 JSONL 指标日志与定期 `split_d_eval` 评测钩子；
  * `tests/test_dapo_marl.py`：CPU 离线单测覆盖 DAPO 裁剪梯度、`token vs turn` 归一化、动态采样全零过滤、分块 Logprob/Entropy 数值与全量 Softmax 精确一致（误差 `< 1e-5`）。
* **验收门控（10-Step `R0` 真实 4090 烟测）**：
  1. 全程 GPU 峰值显存 **`< 42 GiB`**，跨多轮 `sleep ↔ wake_up` 无 OOM、无显存泄漏；
  2. `mean(|new_logprob - vllm_old_logprob|) < 0.05`；
  3. 确认第 2 步起 vLLM 成功挂载递增 `lora_int_id` 新权重；
  4. 无 NaN 梯度、策略熵平稳未瞬间塌缩。

### Phase 4C：受控 MARL 消融实验矩阵（在 `split_b_rl` 上训练，`split_d_eval` 200 题 + `Bamboogle` OOD 评测）
为在单卡算力下获得最高信息密度，按**先主线、后超参**两轮推进（固定随机种子与总 Rollout 预算）：
1. **主线消融（奖励信用阶梯，Multi-LoRA + Sync + Token-norm + `beta=0.01`）**：
   * `Exp-R0`（纯团队分）→ `Exp-R1`（+ 局部信用）→ `Exp-R2`（+ 防循环/超长）→ `Exp-R3`（+ 反事实边际优势）
   * 重点观测曲线：`split_d_eval` 2/3/4-hop EM & F1、Searcher 检索命中与忠实度、重复查询率、平均委派数、策略熵与 KL 漂移。
2. **超参动力学对照（基于最优奖励阶梯）**：
   * `Multi-LoRA vs. Shared-LoRA`
   * `Token-level vs. Turn-level` 归一化
   * `Sync vs. Alternating` 交替冻结更新
   * `KL beta=0.0 vs. 0.01`（观测策略熵与通信语言漂移）

### Phase 4D：Stage 3 Post-RL 标准 SFT（`split_c_rft`，3,000 题）
* 使用 Phase 4C 最优 Multi-LoRA 权重在 `split_c_rft`（`2,000 / 800 / 200` 2/3/4 跳）上做拒绝采样（0-shot，`T=0.6`），通过同一套 `scripts/build_sft_dataset.py` 漏斗过滤出高纯度多跳轨迹；
* 复用 `train/run_sft.py` 在纯 `Qwen3-8B-Base`（或从 SFT 权重续训）上完成 Stage 3 标准 SFT；
* 在 `split_d_eval`（200 题）与 `Bamboogle`（OOD）上给出 **`Base (2-shot) → Stage 1 SFT (0-shot) → Stage 2 MARL (Best) → Stage 3 Post-RL SFT`** 的完整三阶段量化对照与失败归因演化报告。
