
---

# 一、Phase 3A 交接 · 0.3.0-alpha 候选

盘点日期为 2026-12-10（Asia/Shanghai）。Phase 3A 已打通 Teacher 网关并完成 5 题真实烟测。当前应优先处理代理在预算边界的收尾行为。烟测中 5 局都生成了合法动作。全部因预算用尽终止，最终作答率为 0%。本次只盘点现有文件、日志与轨迹。

## 1. Git 与工作区

- 当前分支为 `main`。HEAD 为 `f8c050d3c9490630b452be84d921c58fe8c0983b`，提交信息为 `Add vLLM rollout backend and zero-training Phase 2 probes`。
- 已有标签 `0.1.0`（`782971fdeb254bd454dac652e3f8214f7c7bc058`）和 `0.2.0`（当前 HEAD）。`0.3.0-alpha` 是建议的断点版本，尚无对应提交或标签。
- Phase 3A 的 6 个已跟踪文件有未暂存修改，另有 6 个新文件未跟踪。暂存区为空。下表以写交接文档前的状态为准，本文档写入后也会列为未跟踪文件。

| Git 状态 | 路径 |
|---|---|
| 已修改，未暂存 | `.gitignore` |
| 已修改，未暂存 | `envs/harness.py` |
| 已修改，未暂存 | `envs/protocol.py` |
| 已修改，未暂存 | `envs/retriever.py` |
| 已修改，未暂存 | `rewards/metrics.py` |
| 已修改，未暂存 | `scripts/probe_baseline.py` |
| 新增，未跟踪 | `envs/openai_backend.py` |
| 新增，未跟踪 | `envs/teacher_config.py` |
| 新增，未跟踪 | `scripts/collect_sft_raw.py` |
| 新增，未跟踪 | `scripts/smoke_gateway.py` |
| 新增，未跟踪 | `tests/test_collect_sft_raw.py` |
| 新增，未跟踪 | `tests/test_openai_backend.py` |

普通 `git status` 中没有 `docs/API-DUT.json`、API-DUT 文本资料或 `.env`。已核验忽略规则，并扫描 Git 可见文件和状态输出，配置中的密钥值未出现在这些内容里。SQLite 缓存、真实烟测轨迹和本地测试日志由忽略规则覆盖。若接手前需要固定一个可回退断点，可将上表文件和本文档纳入本地提交，再创建 `0.3.0-alpha` 标签。

## 2. 环境和外部依赖

| 项目 | 当前值 |
|---|---|
| Conda 环境 | `MARL`，解释器为 `/home/yanluo/miniconda3/envs/MARL/bin/python` |
| Python | `3.11.0` |
| PyTorch / CUDA 运行时 | `2.7.1+cu118` / `11.8` |
| vLLM | `0.10.1.1` |
| 本地 GPU / 驱动 | NVIDIA GeForce RTX 4090，`49,140 MiB`（约 48 GiB），驱动 `535.230.02` |
| SearXNG | `http://127.0.0.1:8080/search`，`proxy: null` |
| SearXNG 持久化缓存 | `data/cache/searxng_cache.sqlite` |
| 本地模型与 Tokenizer | `/dataset/yanluo/Qwen3-8B-base` |
| Teacher 默认模型 | `Qwen3-235B-A22B`，CLI 的 `--model` 可覆盖 |

项目的检索、预算和本地模型路径见 [base_qwen3_8b.yaml](../configs/base_qwen3_8b.yaml)。Teacher 由 [teacher_config.py](../envs/teacher_config.py) 在每次运行时从本地 `docs/API-DUT.json` 读取 `baseurl`、`endpoint`、`API-key`、`modelname`。可选 JSON 字段为 `concurrency`、`timeout_sec`、`disable_thinking`，默认分别为 `4`、`120`、`true`。真实网关通过非流式 Chat Completions 方式接入，响应的 `reasoning_content` 或 `reasoning` 独立保存。该配置由运行机器本地提供。

Phase 2 曾验证 vLLM Sleep Mode。休眠前为 `42,034 MiB`，休眠后为 `742 MiB`，唤醒后为 `41,842 MiB`。真实 Teacher 采集依赖网关与本地 Tokenizer，评测日志与 GPU 测试记录可在本机查看。 [Sleep Mode 实测](../outputs/phase2_probes/sleep_smoke.json)

## 3. 复跑命令及最近执行状态

从项目根目录以 `MARL` 环境运行。以下结果来自既有记录。

| 复跑命令 | 最近一次状态 |
|---|---|
| `python -m pytest -q` | 2026-12-10 17:29，26 项通过，用时 4.22 秒。 [单测日志](../ccfa-workfiles/checks/phase-3a/build/pytest.log) |
| `python -u scripts/smoke_test.py` | 2026-12-10 17:21，Phase 1 四项通过。真实 SearXNG 的 SQLite 命中为 2.002 ms。 [Phase 1 日志](../ccfa-workfiles/checks/phase-3a/build/phase1.log) |
| `python -u scripts/probe_baseline.py --mode mock --limit 12` | 2026-12-10 17:21，G1/G2 各 12 局及探索 96 局结束，四项报表完成。该次使用了独立的 `--output-dir`。 [Phase 2 Mock 日志](../ccfa-workfiles/checks/phase-3a/build/phase2.log) |
| `python -u scripts/smoke_gateway.py --limit 5` | 2026-12-10 17:29，真实 Level 1 HTTP 200，Level 2 完成 5 道题的轨迹落盘。协议通过率 100%，最终作答率、EM 和 Token-F1 均为 0%。 [网关烟测日志](../ccfa-workfiles/checks/phase-3a/build/gateway.log) |

网关烟测会发起真实网关与检索请求，并写入默认模型名对应的轨迹文件。保留当前快照时，可通过 `--output-dir` 指定新目录。

## 4. Phase 3A 未决问题

真实烟测使用 `Qwen3-235B-A22B`，29 次推理均返回 HTTP 200。12 次已执行的 SearXNG 查询均有文档返回，缓存命中率为 0%。5 题的 `answer_in_raw_docs` 与 `answer_in_reports` 均为 `false`，判断依据是归一化答案别名匹配。平均每题耗时 8.81 秒，平均/最大单轮生成 token 为 19.48/38，平均/最大整局 token 为 1,276.6/1,808，均按本地 Qwen Tokenizer 计数。没有观测到原生思考字段或超长截断。 [5 题原始轨迹](../outputs/phase3_smoke/qwen3_235b_a22b_smoke.jsonl)

下表以轨迹中的模型输出轮次为单位。D 为 Coordinator 的 `delegate`，S 为 Searcher 的 `search`，R 为 Searcher 的 `report`，星号表示该动作触发上限，已记录但未执行。表中分别列出触限前的两轮行为和触发门控的动作。

| `question_id` | 跳数 | `termination_reason` | 委派 / 检索执行数 | 动作序列 | `answer_in_raw_docs` | 触限前第 2 轮 | 触限前第 1 轮 | 触限动作 |
|---|---:|---|---:|---|---|---|---|---|
| `3hop1__20961_87850_31944` | 3 | `search_limit` | 1 / 2 | D → S → S → S* | false | Searcher 检索 `1824 choosing president authority body term length`，已执行 | Searcher 检索 `presidential election 1824 authority body term length`，已执行 | Searcher 提议检索 `1824 US presidential election authority body term length`，未执行 |
| `3hop2__337255_609509_83343` | 3 | `delegation_limit` | 4 / 4 | D → S → R → D → S → R → D → S → R → D → S → R → D* | false | Searcher 检索 `Sajik Arena related entities location clues`，已执行 | Searcher 报告仍未找到 Sajik Arena 的位置，需要额外上下文或替代检索方式 | Coordinator 提议查 Koksan 制造商所在国家，第 5 次委派未执行 |
| `2hop__712106_2630` | 2 | `search_limit` | 1 / 2 | D → S → S → S* | false | Searcher 检索 `Tarbagatai Mountains country`，已执行 | Searcher 检索 `Tarbagatai Mountains location`，已执行 | Searcher 提议检索 `Tarbagatai Mountains country location`，未执行 |
| `2hop__5430_5418` | 2 | `search_limit` | 1 / 2 | D → S → S → S* | false | Searcher 检索 `Oklahoma School of Science and Mathematics city mayor`，已执行 | Searcher 检索 `Oklahoma School of Science and Mathematics location`，已执行 | Searcher 提议检索 `Oklahoma School of Science and Mathematics city`，未执行 |
| `4hop1__38130_8966_31714_69700` | 4 | `search_limit` | 1 / 2 | D → S → S → S* | false | Searcher 检索 `countries that recognized Gaddafi's government early`，已执行 | Searcher 检索 `United States poverty line`，已执行 | Searcher 提议检索 `poverty line in the United States`，未执行 |

### 待修复位置

- [envs/harness.py](../envs/harness.py#L197-L223) 的预算门控在模型生成并解析动作后执行。4 个 `search_limit` 样本在同一子任务里两次检索后都选择了第 3 次 `search`，随即整局结束，Searcher 没有再得到汇报机会。另 1 局在 4 次委派后选择第 5 次 `delegate`，门控直接终止，Coordinator 没有再得到终答机会。
- [configs/base_qwen3_8b.yaml](../configs/base_qwen3_8b.yaml#L11-L14) 中每子任务上限为 2 次检索，每局上限为 6 次检索和 4 次委派。4 个检索终止样本的整局检索数均为 2，因此实际触发的是每子任务上限。另 1 局在整局仅检索 4 次时触发委派上限。
- 当前 Teacher 提示描述了合法动作和短思考要求，Harness 在委派或检索观察消息中未给出剩余额度。建议接手时先在 Mock 中覆盖两类边界：最后一次检索后提示 Searcher 汇报已有证据或明确不足，最后一次委派完成后提示 Coordinator 收尾。保留实际工具调用的硬上限，并分别检查协议通过率和最终作答率。5 题已返回的文档均未命中标注别名，修复收尾流程后仍需单独复核检索质量。

---

下面分为两部分：第一部分是直接发给 **Codex** 的收尾交接指令（让它把本地代码状态、未提交改动和烟测明细整理成标准交接文档）；第二部分是我整理的**项目总体进度与交接清单**，你可以连同 Codex 生成的文档一起交给 **Antigravity** 接手开发。

---

# 二、 项目总体进度

## 1. 项目定位与硬约束

* **目标**：单卡 **48GB RTX 4090** 上搭建白盒化 **2-Agent 多智能体强化学习（MARL）** 平台，基于本地 SearXNG 实时网页检索与 `MuSiQue-Ans` 数据集，完整走通 **`Warmup SFT → MARL (DAPO) → Post-RL 标准 SFT`** 全流程。
* **技术栈**：`Qwen3-8B-Base` + 单基座 Multi-LoRA（`coordinator` / `searcher`）+ `vLLM`（`enable_lora=True`, `enable_sleep_mode=True`）+ 轻量 PyTorch/TRL + `Liger-Kernel` + 本地 SearXNG（配 SQLite 持久化缓存）。
* **核心规格文档**：仓库内 `docs/PROJECT_SPEC.md`（根目录 `PROJECT_SPEC.md` 软链指向该文件）。

## 2. 各阶段完成度总览

| 阶段 | 状态 | Git 节点 | 核心产出与已验证结论 |
| --- | --- | --- | --- |
| **Phase 1：工程底座与数据** | **已完成** | `782971f` (`0.1.0`) | 完成 `MuSiQue-Ans` 去时变题与实体零重叠四切分（`split_a_sft` 1,200 / `split_b_rl` 8,000 / `split_c_rft` 3,000 / `split_d_eval` 200 + `Bamboogle` 122）；打通本地 SearXNG + SQLite 缓存（冷查 `2.43s`，命中 `0.457ms`）；完成 2-Agent Harness 与在线 Token 级 `loss_mask` 零泄漏校验（`< |
| **Phase 2：vLLM 接入与 4 探针** | **已完成** | `f8c050d` (`0.2.0`) | 验证 48GB 卡 `vLLM Sleep Mode` 显存释放（`42,034 MiB → 742 MiB`，释放 `41.3 GB`）；实测 `Qwen3-8B-Base` 零训练 4 探针，证实纯 Base 因不会止停导致协议失败率 `91.67%`、`Pass@8 = 3.33%`（`96.67%` 落在全零死亡区），坐实 Stage 1 Warmup SFT 必要性。 |
| **Phase 3A：网关适配与烟测** | **代码完成，烟测暴露 1 个待修阻塞** | 待 Codex 确认是否已提交 | 已完成基于 `docs/API-DUT.json` 的 OpenAI 兼容网关后端、两级烟测与断点续采脚本（`26` 项 `pytest` 全过）。`Qwen3-235B-A22B` 网关连通正常（`enable_thinking: false` 生效、单题 `8.81s`、协议通过率 `100%`），但 5 题烟测最终作答率为 `0%`（4 局触搜索上限、1 局触委派上限）。 |
| **Phase 3B：数据采集与 Stage 1 SFT** | **待启动** | — | 待修好 Harness 预算收尾后，采集 `split_a_sft` 原始轨迹 → 设计过滤漏斗 → 编写 `train/run_sft.py` 分别训练 `adapter_coord` / `adapter_search` → 0-shot 复跑 Phase 2 探针验收。 |
| **Phase 4：MARL DAPO 与 Stage 3 SFT** | **待启动** | — | 实现 `R0 → R1 → R2 → R3` 渐进奖励消融、`train/run_dapo_marl.py`（同步/交替更新、Token/Turn 归一化、Clip-Higher 与小 KL 锚点）及 Stage 3 拒绝采样 SFT。 |

---