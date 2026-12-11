# Phase 4C · MARL 消融实验矩阵与学习观察指南（`PHASE4C_ABLATION_GUIDE.md`）

> **定位**：面向单卡 48GB 4090 的白盒 MARL 学习实验手册。所有配置严格遵守**单变量控制原则**（每组仅改动 1 个变量，固定 `seed=42`、`max_steps=40`、`eval_every_steps=10`、`eval_limit=60`），每组约耗时 `2.0–2.5 小时`，可直接通过 `train/run_dapo_marl.py --runs` 单进程无缝串跑（全程显存稳态 `36.5–40.5 GiB`，跨实验 0 毫秒归零）。

---

## 一、实验矩阵总览（2 个系列，共 8 组）

### 系列 1：多智能体信用分配阶梯（`R0 → R1 → R2 → R3`）
统一锚点：`adapter_mode=multi`、`loss_norm=token`、`update_schedule=sync`、`kl_beta=0.01`、`eps_low=0.20 / eps_high=0.28`。

| 配置文件 | 唯一变动变量 | 核心学习假设 | 重点观察指标（`metrics.jsonl` & 评测） |
|---|---|---|---|
| [r0_team.yaml](../configs/ablations/r0_team.yaml) | `reward_stage: R0`（纯团队分） | 建立无局部信用时的 MARL 基线 | 观察 `eval_em / eval_token_f1` 是否提升缓慢、`zero_var_skip_rate` 是否偏高，以及 Probe 3 中“好 Searcher 被坏 Coordinator 连累”的残留比例 |
| [r1_credit.yaml](../configs/ablations/r1_credit.yaml) | `reward_stage: R1`（+ 局部信用） | 给 Searcher 引用忠实度与 Coordinator 汇报对齐加塑造分，缓解“好员工被错杀” | 对比 `R0`：**`zero_var_skip_rate` 是否显著下降**（原本全 0 组开始出现有效梯度方差）、3/4-hop `eval_token_f1` 是否提速、Searcher 虚假引用是否减少 |
| [r2_efficiency.yaml](../configs/ablations/r2_efficiency.yaml) | `reward_stage: R2`（+ 防死循环/超长） | 抑制重复查询、重复委派与 `<reason>` 冗余膨胀（**同时作为系列 2 的统一锚点**） | 对比 `R1`：观察平均步时 `step_sec` 与查询冗余是否下降，同时警惕是否因惩罚过重导致推理深度缩短（`eval_em` 下降） |
| [r3_counterfactual.yaml](../configs/ablations/r3_counterfactual.yaml) | `reward_stage: R3`（+ 反事实边际优势） | 固定上游委派 $d_k$ 重采无状态 Searcher（`cf_prob=0.25, cf_rollouts=4`），剥离任务难易度偏差 | 对比 `R2`：直观感受 **COMA 风格反事实基线** 的性价比——额外 `cf_rollouts` 耗时 vs. Coordinator 委派质量与最终 `eval_em` 增益 |

### 系列 2：MARL 超参动力学对照（均以 `r2_efficiency.yaml` 为统一锚点，每次严格只改 1 项）

| 配置文件 | 唯一变动变量（相对 `R2`） | 核心学习假设 | 重点观察指标 |
|---|---|---|---|
| [h1_turn_norm.yaml](../configs/ablations/h1_turn_norm.yaml) | `loss_norm: token → turn` | 轮次级归一让 15-token 的 `<search>`/`<answer>` 与 80-token 的 `<reason>` 获得同等梯度权重 | 对比 `R2`：观察 `clip_frac`、`entropy` 变化与收敛速度——验证“短动作决策是否长期被长思考 Token 稀释” |
| [h2_alternating.yaml](../configs/ablations/h2_alternating.yaml) | `update_schedule: sync → alternating (interval=2)` | 交替冻结一角色更新另一角色，缓解多智能体同步更新导致的环境非平稳性（Non-stationarity） | 对比 `R2`：观察 `loss` 与 `kl_sft` 曲线是否更平滑，以及同等优化步数下的 `eval_em` 差异 |
| [h3_no_kl.yaml](../configs/ablations/h3_no_kl.yaml) | `kl_beta: 0.01 → 0.0` | 撤掉 Stage 1 SFT 的 KL 锚点，直接观察 RL 策略熵与通信语言漂移 | **最具教学价值的曲线之一**：对比 `R2`，看 `entropy` 是否快速塌缩、`eval_answered_rate` 是否下滑、抽检生成轨迹是否出现“黑话/格式漂移” |
| [h4_shared_lora.yaml](../configs/ablations/h4_shared_lora.yaml) | `adapter_mode: multi → shared` | 单套共享 LoRA 同时吃 Coordinator（规划）与 Searcher（检索）梯度，检验是否存在角色梯度冲突 | 对比 `R2`：观察同步数下 `eval_em`、`entropy` 与 `kl_sft`——验证“一脑两用”还是“术业专攻（Multi-LoRA）”更优 |

---

## 二、推荐启动顺序与单进程防抢占命令（待 4090 空闲执行）

### 0. 先跑 10-step `R0` 快速终验（验证 `0.42` + `36.5 GiB` 动态底线）
```bash
python -u train/run_dapo_marl.py \
  --config configs/ablations/r0_team.yaml \
  --max-steps 10 \
  --output-dir outputs/phase4b_r0_smoke
```

### 1. 夜间队列 A：系列 1 奖励阶梯（4 组单进程无缝串跑，预计 ~9–10 小时）
```bash
python -u train/run_dapo_marl.py --runs \
  configs/ablations/r0_team.yaml:outputs/phase4c/r0_team \
  configs/ablations/r1_credit.yaml:outputs/phase4c/r1_credit \
  configs/ablations/r2_efficiency.yaml:outputs/phase4c/r2_efficiency \
  configs/ablations/r3_counterfactual.yaml:outputs/phase4c/r3_counterfactual
```

### 2. 夜间队列 B：系列 2 超参动力学（`Multi-LoRA` 3 组单进程串跑，预计 ~6–7 小时）
```bash
python -u train/run_dapo_marl.py --runs \
  configs/ablations/h1_turn_norm.yaml:outputs/phase4c/h1_turn_norm \
  configs/ablations/h2_alternating.yaml:outputs/phase4c/h2_alternating \
  configs/ablations/h3_no_kl.yaml:outputs/phase4c/h3_no_kl
```

### 3. 单独启动 `Shared-LoRA` 对照组（因 `adapter_mode: shared` 需独立初始化，预计 ~2 小时）
```bash
python -u train/run_dapo_marl.py \
  --config configs/ablations/h4_shared_lora.yaml \
  --output-dir outputs/phase4c/h4_shared_lora
```

---

## 三、每跑完一组必看的 5 条诊断曲线（如何读懂 MARL 训练日志）

1. **`eval_em` & `eval_token_f1`（硬实力）**：看是否稳定超过 Stage 1 SFT 0-shot 基线（`18.33% EM / 26.94% F1`）；
2. **`entropy`（探索健康度）**：Stage 1 起点约 `0.36`。健康区间约 `0.15–0.45`；若跌破 `0.05` 说明策略熵塌缩（过早确定化），若飙升说明策略发散；
3. **`kl_sft`（离 SFT 锚点距离）**：`beta=0.01` 下通常稳定在 `0.01–0.15`；与 `h3_no_kl` 对照最能看出 KL 的“缰绳效应”；
4. **`zero_var_skip_rate`（梯度利用率）**：起点约 `0.50`。若训练中后期因题目变简单而持续升高（全对组变多）是好事，但若因策略崩坏（全错组变多）而升高则是危险信号——必须结合 `mean_reward` 一起看；
5. **`logprob_diff_vllm_pt` & `peak_vram_gib`（工程健康红线）**：`logprob_diff` 应稳定 `< 0.05`，`peak_vram_gib` 应稳在 `39.5–41.5 GiB < 42.0 GiB`。
