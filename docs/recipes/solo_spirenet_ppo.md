# 单人 RL 微调管线：SpireNet PPO 配方移植说明（`SOLO_SPIRENET_RECIPE.md`）

- **目标基座**：`SpireToE2EStudent`（70.6M 参数，从 B2 `spire_student_ema_12.3M_bf16.pt` 或后续 B3 学生模型出发，面向超越 SpireNet 老师）。
- **改动范围**：仅修改 `mopd_sh/rl_finetune/` 下的单人 PPO 模块，**零修改 `spirenet/` 下任何文件**（能 `import` 复用的模块全部直接复用）。
- **核心依据**：
  - SpireNet 官方训练规范与源码：`spirenet/docs/TRAINING.md`（L26–52, L120–135）、`spirenet/py/spire/{rewards,temperature,hlgauss_migration,rollout,trainstep,hard_case,actor,learner,model}.py` 及生产配置 `S35v3 / S44f / S49`。
  - 单人历史诊断：`RESEARCH_next_solo_20261209_independent.md`、`REVIEW_fork_sampling.md`。
  - 多人 PPO 踩坑结论（`mopd_sh/multiplayer/train/{mp_ppo,mp_student,train_mp_ppo}.py`）：
    1. 采样温度过高会让 rollout 策略远弱于贪心部署策略；
    2. 从蒸馏学生继承的 Critic 会系统性高估价值，必须零初始化输出层 + 完整对局 MC 预热（C0）+ 顶层解冻；
    3. 熵奖励若作用于未受 KL 锚定的动作子空间，会把未锚定动作推高漂移，必须将熵限制在 KL 锚定子空间上。

---

## 一、逐项对比：SpireNet 原版 vs 单人 RL 实现 vs 差异与原因

### 总览表

| # | 配方模块 | SpireNet 原版实现 | 我们的单人 RL 实现 | 关键差异与原因 | 消融 CLI 开关 |
|---|---|---|---|---|---|
| **1** | **奖励塑形 + 衰减 + 折扣解耦** | `floor=0.01, elite=0.02, boss=0.1, win=1.0, death=-0.1, hp_coef=0.1`；`rewards.gamma=0.9998`, `gae.gamma=1.0`；按 update 数在 `shaping_fade_updates`（4000）内把 `floor/elite/boss` 线性衰减到 `shaping_end_scale=0.25`。 | 直接复用 `spire.rewards.RewardConfig / step_reward / room_reward`；`ppo_math.shaping_scale_at()` 按 C1 update 线性衰减 `1.0 → 0.25`；`PPORolloutBuffer` 严格分离 `reward_gamma=0.9998` 与 `gae_gamma=1.0`。 | **与 SpireNet 100% 数值对齐**。原先单人管线把 `reward_gamma` 和 `gae_gamma` 混为同一个 `0.9998` 且旧衰减按 `urows` 降到 `0.5`，现已解耦对齐。 | `--reward-floor/elite/boss/win/death`, `--hp-coef`, `--reward-gamma`, `--gae-gamma`, `--shaping-fade-updates`, `--shaping-end-scale` |
| **2** | **`macro_micro` GAE + 跨段拼接** | `spire/rollout.py`：`GAEConfig(gamma=1.0, lam=0.99, macro_micro=True, lam_macro=0.99, lam_micro=0.99, stitch_segments=True)`；战斗内 micro 与战斗外 macro 分轨计算，按 `combat_id` 边界衔接并跨 segment 拼接。 | 直接 `import` 并调用 `spire.rollout.{GAEConfig, Segment, SegmentEnd, EpisodeMeta, gae, stitch_joins}`；`PPORolloutBuffer` 为每个槽位跨窗口持久化 `combat_id` 与上一帧 `in_combat` 状态，在窗口边界自动做 `stitch_joins`。 | **直接复用 SpireNet 原生实现**，避免重造轮子引入边界 bug。唯一适配是增加跨窗口 `combat_id` 持久化（适配单人同步多窗口采样缓冲）。支持切回 `--gae-mode standard` 做消融。 | `--gae-mode {macro_micro,standard}`, `--gae-lambda`, `--gae-lam-macro`, `--gae-lam-micro`, `--segment-len`, `--no-stitch-segments` |
| **3** | **HL-Gauss 51-bin 分布价值头 + Critic 防高估** | `model.value_bins=51, vmin=-0.5, vmax=2.5, sigma=0.05`；`spire.model.hl_gauss_probs` 计算交叉熵目标；从标量 ckpt 迁移时用 `hlgauss_migration.py` 的指数族投影。 | `StudentRLWrapper` 新增 `val_dist_combat` / `val_dist_run`（51-bin, `[-0.5, 2.5], σ=0.05`）并直接复用 `spire.model.hl_gauss_probs`；新增 `aux_floors` / `aux_hp` 辅助头。**结合多人教训 #2**：默认启动 `--zero-init-value-head`（输出权重置 0、偏置设为均值 `0.0` 的平滑高斯分布，彻底抹除蒸馏学生高估偏置）；C0 默认仅用完整对局真实 MC 回报（`tea_w=0.0`）预热；保留 `--hlgauss-migrate-from-scalar`（供从已标定标量 RL ckpt 迁移）及 `--value-bins 0 --value-norm`（供标量 ValueNorm 消融）。 | **关键差异**：SpireNet 从已收敛标量 RL critic 迁移所以保留旧权重；我们从纯蒸馏学生 B2/B3 起步，其旧标量头严重高估且在 `T=0.65` 下偏移巨大，因此**默认零初始化 + C0 完整局 MC 预热**。此外 EMA 权重仍以标准 `SpireToE2EStudent` `state_dict` 保存（`strict=True` 无缝兼容推理与评测脚本），HL-Gauss/Critic 扩展头存在额外键 `rl_heads_state_dict`。 | `--value-bins`, `--value-vmin`, `--value-vmax`, `--value-sigma`, `--zero-init-value-head / --no-zero-init-value-head`, `--hlgauss-migrate-from-scalar`, `--value-norm`, `--c0-teacher-weight`, `--aux-floors-coef`, `--aux-hp-coef` |
| **4** | **`exploration_by_kind` + `combat_temperature` + 精确行为修正 + KL 子空间熵** | `spire/temperature.py` + `actor.py`：战略界面 `MAP(1):0.01, CARD_REWARD(5):0.025, EVENT(6):0.025, SHOP(7):0.025, REST(8):0.025` 混入均匀探索（`choice_uniform=True`, `exclude_discard_potion_uniform=True`）；战斗内按 `combat_temperature`（Silent 0.80 / Fool & Ironclad 0.85）采样；每步存储行为温度，Learner 精确复算行为对数概率。 | 直接复用 `spire.temperature.{exploration_table, step_temperatures, tempered_log_probs, choice_uniform_probs}`；在 `PendingStep` / `FinalizedTransition` 中逐行保存 `kind` 与 `beh_temp`，rollout 与 learner 使用同一 `behavior_log_probs()`（精确混合探索分布 + 逐行温度）计算 `old_logp` 与 `new_logp`（IS ratio 精确为 1.0）。**战斗默认温度取 `0.65`**（详见 §二论证）。**结合多人教训 #3**：默认开启 `--entropy-kl-subspace-only`，当开启老师 KL 时仅对 `teacher_probs > 0` 的受锚定合法动作子空间计算熵（`compute_subspace_entropy`），对非锚定动作梯度严格为 0。 | **两处有意识差异**：(1) 战斗温度默认 `0.65`（低于 SpireNet 的 `0.80–0.85`），因为 B2 学生是 70M 6 角色蒸馏模型而非从零训了 10B 步的单角色 RL 网络，logit 尖锐度更低（§二给出实测数据）；(2) 新增 KL 子空间熵遮罩，防止多人踩坑的“未受 KL 约束动作被熵奖推高漂移”。 | `--combat-temperature`, `--student-rollout-temp`, `--exploration-by-kind`, `--no-exploration-choice-uniform`, `--no-exclude-discard-potion-uniform`, `--entropy-kl-subspace-only / --no-entropy-kl-subspace-only`, `--ent-coef-start/end/by-kind` |
| **5** | **高置信决策二次抽样（Confident Subsampling）** | `spire/learner.py`：`confident_tau=0.90, confident_keep=0.20`，战略界面 `[1,5,6,7,8]` 豁免；保留行做无偏权重修正。 | `ppo_math.subsample_confident_rows()`：用 `beh_max_prob >= 0.90` 判定高置信（**基于状态行为分布 `max_a π_beh(a|s)` 而非所选动作概率，避免选择偏差**），战略界面 `[1,5,6,7,8]` 强制豁免；对抽中保留的高置信行赋予精确逆概率权重 **`w = 1 / keep`（默认 `5.0`）**，作用于 policy、value、KL、entropy 及辅助头损失（`ipw_all` 模式），支持 `ipw_value / state_only / off` 消融。 | **更严格的无偏判定**：若按 `exp(old_logp(a_t))` 抽样会因选到次优动作而产生条件偏差；按 `beh_max_prob`（仅依赖状态 $s_t$）配合 `1/keep` 权重在数学上对全批次梯度期望严格无偏（单测验证期望相对误差 < 1%）。 | `--confident-tau`, `--confident-keep`, `--confident-exempt-kinds`, `--confident-unbiased-mode {ipw_all,ipw_value,state_only,off}` |
| **6** | **困难局重放（`seed_replay`）与绝对种子安全** | `spire/hard_case.py`：`LossSeedPool` 记录最近输掉的正常局种子，以 `p_hard` 概率重放（上限 `max_replays`、过期 `max_age_updates`）；另含 Linux 专属 `midrun_fork`（COW 中途分叉）。分开统计正常局与困难局胜率。 | `SoloLossSeedPool` 直接封装复用 `spire.hard_case.{HardCaseConfig, LossSeedPool, EpisodeJob}`；默认 `--hard-case-mode seed_replay --hard-case-p 0.30 --hard-case-pool-size 512 --hard-case-max-replays 3 --hard-case-max-age-updates 3000`。**不做 `midrun_fork`**（需 Linux `--search` 且显著增加内存与宿主状态复杂度，本阶段按需求跳过）。**双重硬屏障拦截评测种子**：`load_all_excluded_seeds()` 自动扫描 `spirenet/eval/panels/*.json`（`blind1000 / dev1000 / dread1000 / GATE_*`）与 `mopd_sh/panels/picks_6x1000_panel.json`（共 **20,400 个评测种子**），外加硬编码拦截 `[3_000_000, 4_000_000)` 保留段——在采样、入池、出池三处全部硬拒绝；重放局输掉后严禁再次入池；训练日志分别记录 `normal_wr` 与 `replay_wr`。 | 跳过 `midrun_fork`（跨平台兼容 + 降低实现与运维风险）；默认 `p_hard=0.30`（比 SpireNet 后期 `0.50` 温和，避免早期学生输局过多导致新种子覆盖不足，可通过 `--hard-case-p` 自由调整）。 | `--hard-case-mode {off,seed_replay}`, `--hard-case-p`, `--hard-case-pool-size`, `--hard-case-max-replays`, `--hard-case-max-age-updates` |
| **7** | **提速与 Critic 主干顶层解冻** | 1 PPO epoch，minibatch 8192，共享/独立小网络（19M），高并行 4×5090 + `torch.compile`。 | 默认 `--ppo-epochs 1 --minibatch-size 8192`；新增 **`--critic-mode top_k_split --critic-unfreeze-top-k 1`**（克隆学生主干最顶层 1 个 Block 接在 `x_{L-1}.detach()` 后再送入 `ValueModule` + HL-Gauss 51-bin，既给 Critic 提供独立可训练高层表征共 14.2M 可训参数，又对底部 5 层蒸馏策略主干实现 **0.000 价值梯度泄露**，且仅增 ~10% 单次前反向开销，远低于完整 `decoupled` 的 +100%）；C0 时底部 5 层走 `torch.no_grad()` 直接提速 **2.4×**；新增 `--compile` / `--compile-mode` 开关（默认 **OFF**）。 | 针对 70M 大主干的定制折中：SpireNet 19M 网络主干小可以直接全解冻共享；70M 蒸馏学生若让未收敛 Critic 反传进全部 6 层主干会破坏蒸馏表征，若完全冻结又会导致旧版 `EV=0.26`。`top_k_split(K=1)` 同时解决 EV 表达力、零策略污染与速度三者矛盾；同时保留 `--critic-mode shared` 和 `decoupled` 供消融。 | `--ppo-epochs`, `--minibatch-size`, `--micro-bs`, `--critic-mode {top_k_split,shared,decoupled}`, `--critic-unfreeze-top-k`, `--critic-backbone-lr-scale`, `--compile`, `--compile-mode`, `--no-teacher-kl` |

---

## 二、默认 `combat_temperature = 0.65` 的实证与理论论证

### 1. 历史教训边界
- **`T = 1.0` 不可用**：Stage C v1 实测（`REVIEW_fork_sampling.md`），同权重切 `T=1.0` 会让 6 角色胜率当场暴跌 **−19.6 到 −28.1 pp**（Ironclad 88.5%→60.4%、Fool 64.5%→44.9%），PPO 退化为学习“在频繁低级失误下少输”，导致最终贪心胜率反降 −8.5 pp。
- **多人教训**：多人 PPO 将采样温度降至 `T = 0.5` 后恢复正常；但在单人 1 角色 ~500–600 步长局中，`T = 0.5` 会使接近决策的探索略偏保守，且更难跳出蒸馏老师的局部模式。

### 2. B2 真实战斗 Logit 实测数据（Mac SpireHost，IRONCLAD + SILENT 192 真实决策，138 战斗步）
在真实 B2 检查点（`spire_student_ema_12.3M_bf16.pt`）上直接采集真实战斗帧，统计不同温度下的决策分布特征：

| `combat_temperature` | 平均 `max_p` | 平均非 Top-1 概率（~600 步偏离次数） | 平均战斗熵 $H$ | 高置信比例（`max_p >= 0.90`） | 明确步（原始 $p_1 \ge 0.90$）误采率 | 胶着步（原始 $p_1 \le 0.70$）探索率 |
|---:|---:|---:|---:|---:|---:|---:|
| `0.50` | 0.6847 | 0.3153 (~189 步) | 0.6668 | 42.0% | `0.0002` (0.02%) | 52.3% |
| **`0.65`（默认）** | **0.6579** | **0.3421 (~205 步)** | **0.7388** | **37.0%** | **`0.0009` (0.09%)** | **55.8%** |
| `0.80` | 0.6342 | 0.3658 (~220 步) | 0.8062 | 31.2% | `0.0030` (0.30%) | 58.6% |
| `1.00` | 0.6059 | 0.3941 (~236 步) | 0.8916 | 27.5% | `0.0091` (0.91%) | 61.5% |

### 3. 为什么选择 `0.65` 作为单人默认起点？
1. **明确战术步的“手滑率”直降 10×**：相比 `T=1.00`（0.91%）和 `T=0.80`（0.30%），`T=0.65` 把明显最优步的随机误采压低至 **0.09%**（每局 150 个明确步中平均仅 0.14 次低级失误，相比 `T=1.0` 的 ~1.4 次和 `T=0.8` 的 ~0.45 次显著更接近贪心部署策略），避免 rollout 胜率塌方。
2. **保留 91% 的胶着步探索度**：在模型真正犹豫的胶着战斗步（$p_1 \le 0.70$）上，`T=0.65` 仍保留 **55.8%** 的非 Top-1 探索概率（为 `T=1.0` 61.5% 的 91%，显著高于 `T=0.50` 的 52.3%）。
3. **配合高置信二次抽样放大提速红利**：`T=0.65` 将高置信步比例从 27.5% 提升到 **37.0%**，与 `confident_tau=0.90, confident_keep=0.20` 协同进一步压缩冗余反传。
4. **消融建议**：G4 上可按角色做快速扫描——对探索需求更高的弱势角色（如 Fool / Silent）可尝试 `--combat-temperature 0.75`，对已高胜率角色（Ironclad / Defect）可稳守 `0.60–0.65`。

---

## 三、Mac 实测 Learn 吞吐与 G4 性能预估

### 1. Mac 实测数据（CPU FP32, `OMP_NUM_THREADS=1`, 70.6M B2 真实权重, 真实 SpireHost 帧）

| 测试项 | 配置 | 实测速度 | 相对旧版加速 |
|---|---|---:|---:|
| **C0 价值预热（微批 `micro_bs=32`）** | `top_k_split(K=1)`, HL-Gauss 51-bin, 底部 5 层 `no_grad` | **`142.8 train-rows/s`** | **2.41×**（对比全主干反传） |
| **旧版 v2 C1 Learn（微批 `micro_bs=32`）** | `shared` 标量 Critic, `2 epochs`, `keep=1.0` | `59.3 train-rows/s` → **`29.6 rollout-rows/s`** | `1.00×`（基线） |
| **新版 SpireNet C1 Learn（微批 `micro_bs=32`）** | `top_k_split(K=1)`, HL-Gauss 51-bin, `1 epoch`, `tau=0.90, keep=0.20`（实测保留率 `67.2%`） | `53.2 train-rows/s` → **`79.2 rollout-rows/s`** | **`2.67×`**（全程均值保留率 ~50% 时 **`~3.6×`**） |
| **端到端 SpireHost 冒烟（`micro_bs=8`, `rollout_bs=32`）** | C0→C1→Resume（含老师 KL 与无老师 KL 两组） | C1 learn **`24.6 – 30.8 rollout-rows/s`**（总端到端 `12.3 – 14.5 u/s`） | — |

> 注：`top_k_split(K=1)` + HL-Gauss 51-bin 仅带来 **~10.2%** 的单步前反向额外耗时（`59.3 → 53.2 train-rows/s`），却换来了零策略主干梯度泄露与完整分布价值头；叠加 `1 epoch`（2×）与 `confident_keep=0.20`（1.5×–2.0×）后，Learn 阶段净提速 **2.7× – 3.6×**。

### 2. G4 吞吐与成本预估（RTX PRO 6000 96GB BF16 / 48 vCPU / `12.35 CU/h`）

基于 G4 实测锚点（`RESEARCH_next_solo_20261209_independent.md`：70M 打包学生纯 GPU BF16 前反向 **`~8,000 train-rows/s`**；纯学生 rollout **`~4,500–6,500 sps`**；旧版 Stage C 含 6 老师 CUDA 图 + 2 epochs 端到端 **`~1,100 sps`**）：

| 运行模式 | 纯 Learn 吞吐（有效 rollout rows/s） | Rollout 吞吐（48 vCPU） | **端到端预估总吞吐** | **每小时样本量 / 成本效率** |
|---|---:|---:|---:|---:|
| **C0 价值预热（`--no-teacher-kl`）** | **`~18,000 – 20,000 rows/s`**（`no_grad` 底部 5 层） | `~4,500 – 5,500 sps` | **`~3,600 – 4,400 sps`** | 500k 样本仅需 **~2–3 分钟（< 0.6 CU）** |
| **C1 纯 SpireNet PPO（`--no-teacher-kl`，推荐超师模式）** | **`~10,700 – 14,400 rows/s`**（开 `--compile` 预计 `~12,500 – 17,500`） | `~4,500 – 5,500 sps` | **`~3,200 – 4,000 sps`** | **11.5M – 14.4M rows/h**（~0.9–1.2M rows/CU） |
| **C1 带老师 KL 锚定（`--use-shared-teacher-graph`）** | **`~10,700 – 14,400 rows/s`** | `~2,200 – 2,800 sps` | **`~1,850 – 2,350 sps`** | **6.7M – 8.5M rows/h**（较旧版 v2 提速 **~1.7×–2.1×**） |

> 一个 `rollout_batch_size=32,768`（4 个 `8,192` minibatch）在 G4 上只需 **`~2.3–3.1 s`** 完成 Learn（旧版 2-epoch 需 ~8.2 s），Learn 耗时占比降至 ~25%–30%，主要瓶颈已完全转回 CPU SpireHost 采样。

---

## 四、验证清单（全部在 Mac 上完成）

1. **回归单测（46/46 全部 PASS）**：
   - `test_stage_c_ppo.py`：11/11 PASS（原有 GAE、KL、clip、beta schedule、seed safety 等无退化）。
   - `test_solo_spirenet_recipe.py`：10/10 PASS（逐项覆盖：奖励塑形衰减与折扣解耦、`macro_micro` GAE 与跨段拼接、HL-Gauss 51-bin 零初始化/标量迁移/packed-dense 一致性/ValueNorm、`exploration_by_kind` + `combat_temperature` + 精确 learner 比率、KL 子空间熵零梯度隔离、高置信二次抽样无偏 IPW 与战略豁免、`seed_replay` + 20,400 评测种子与 `[3M, 4M)` 绝对拦截、`top_k_split` 零策略污染 + EMA `strict=True` 兼容、全部 CLI 消融开关）。
   - 既有 Stage D / Relabel / LossProbe 套件（`test_stage_d_grpo.py` 11/11、`test_multiworld_relabel.py` 5/5、`test_loss_probe_v3.py` 9/9）：全部 PASS。
2. **Mac 真实 SpireHost 端到端冒烟（含 Resume 与 Teacher-KL）**：
   - 组 1（C0 → C1，纯 SpireNet 模式 `--no-teacher-kl`，1 worker × 1 env，真实 70M B2 权重，17s）：顺利完成 C0 预热、保存 `c0_warmstart` 与 `latest_resume_state.pt`、进入 C1 完成 2 步更新（`urows=64`, `kept=27/32 & 10/32`）。
   - 组 2（从 `latest_resume_state.pt` 续训 2 步，14s）：跳过 C0，精确恢复 `step=2 → 4`、`urows=64 → 128`、warmup LR 连续衔接（`4.50e-06 → 6.00e-06 → 7.50e-06`）、`prog_scale` 连续衰减（`1.0 → 0.9994`）；导出的 EMA ckpt 经 `SpireToE2EStudent.load_state_dict(..., strict=True)` 验证 100% 兼容。
   - 组 3（带真实 IRONCLAD 老师 KL + KL 子空间熵，12s）：验证 `rkl=0.0069`, `ent=0.546`, `vf=1.5932`, `kept=21/32` 端到端正常。
3. **硬约束复核**：`spirenet/` 零修改；仓库内零新增 `.pt` 文件；全程 `WANDB_MODE=disabled`、`OMP_NUM_THREADS=1`、未触碰 G4 与 git commit。

---

## 五、G4 启动命令草案（从 B2/B3 出发）

### 方案 A：单角色聚焦超越老师（推荐首试 Silent `15131` 观测红利或 Fool/Necro，纯 SpireNet PPO，无老师 KL 天花板）

```bash
WANDB_MODE=disabled OMP_NUM_THREADS=1 \
python mopd_sh/rl_finetune/train_stage_c_ppo.py \
  --phase both \
  --device cuda --bf16 \
  --init-ckpt mopd_sh/g4_outputs/plan2_b2f40/ckpts/spire_student_ema_12.3M_bf16.pt \
  --host-cmd ${SPIRE_COOP_REMOTE_BASE:-/content/spire_coop}/mopd_sh/run_spirehost_linux.sh \
  --out-dir /content/runs/solo_spirenet_silent_v1 \
  --chars SILENT \
  --workers-per-char 36 --envs-per-worker 8 \
  --worker-startup-concurrency 12 --worker-precollate \
  --no-teacher-kl \
  --c0-target-samples 500000 --c0-batch-size 32768 --c0-epochs-per-batch 2 \
  --c0-lr 3e-4 --c0-teacher-weight 0.0 \
  --target-samples 40000000 \
  --rollout-batch-size 32768 --minibatch-size 8192 --micro-bs 256 \
  --ppo-epochs 1 \
  --reward-floor 0.01 --reward-elite 0.02 --reward-boss 0.1 --reward-win 1.0 --reward-death -0.1 \
  --hp-coef 0.1 --reward-gamma 0.9998 --gae-gamma 1.0 \
  --shaping-fade-updates 4000 --shaping-end-scale 0.25 \
  --gae-mode macro_micro --gae-lambda 0.99 --gae-lam-macro 0.99 --gae-lam-micro 0.99 \
  --value-bins 51 --value-vmin -0.5 --value-vmax 2.5 --value-sigma 0.05 \
  --zero-init-value-head \
  --critic-mode top_k_split --critic-unfreeze-top-k 1 --critic-backbone-lr-scale 0.5 \
  --combat-temperature 0.65 \
  --exploration-by-kind "MAP=0.01,CARD_REWARD=0.025,EVENT=0.025,SHOP=0.025,REST=0.025" \
  --ent-coef-start 0.005 --ent-coef-end 0.001 --entropy-kl-subspace-only \
  --confident-tau 0.90 --confident-keep 0.20 --confident-unbiased-mode ipw_all \
  --hard-case-mode seed_replay --hard-case-p 0.30 \
  --hard-case-pool-size 512 --hard-case-max-replays 3 --hard-case-max-age-updates 3000 \
  --lr 1.5e-5 --lr-min 3e-6 --lr-v 1e-4 --lr-v-min 2e-5 \
  --kl-lr-target 0.004 --ema-decay 0.9985 \
  --milestone-rows 2000000 --milestone-eval --eval-n-seeds 200 --eval-seed-offset 200 \
  --save-every-sec 600
```

### 方案 B：全 6 角色带老师弱 KL 锚定（防遗忘保底版，适合先验证稳定性）

在方案 A 基础上仅需调整以下 4 项：
1. 去掉 `--no-teacher-kl`，加上 `--use-shared-teacher-graph --teacher-graph-cover-batch --teacher-graph-extended-tokens`；
2. `--chars IRONCLAD SILENT DEFECT REGENT NECROBINDER FOOL --workers-per-char 6 --envs-per-worker 8`；
3. `--beta-schedule "IRONCLAD=0.02:0.005,SILENT=0.02:0.005,DEFECT=0.02:0.005,REGENT=0.02:0.005,NECROBINDER=0.02:0.005,FOOL=0.02:0.005"`（确保 `--entropy-kl-subspace-only` 保持开启）；
4. 如需进一步压榨 GPU 学习速度，可尝试开启 `--compile --compile-mode default`（先做 5 分钟冒烟确认 CUDA Graph / dynamic shapes 无额外重编译后再长跑）。

> **断点续训**：若作业中断，原命令追加 `--resume-ckpt /content/runs/solo_spirenet_silent_v1/ckpts/latest_resume_state.pt` 即可完整恢复策略/EMA、HL-Gauss 与 Critic 顶层权重、优化器状态、步数及 `shaping_fade` 进度。


---

## 附：已放弃的早期单人 RL 实验结论（代码未收录）

在确定上述 SpireNet v2.0 配方版单人 PPO 之前，我们先后验证并放弃了两条路线（本公开仓库不收录相关实验代码，仅保留结论供参考）：

1. **早期 Stage C PPO v1（`T=1.0` + 冻结主干标量 Critic + 混合 MC/老师目标）**：将蒸馏学生直接切到 `T=1.0` 采样会导致 6 角色 rollout 胜率当场暴跌 **−19.6 ~ −28.1 pp**，策略被迫在“频繁低级失误”的分布外状态上优化；叠加冻结主干下 0.7×MC 与 0.3×老师价值目标冲突，最终在 `blind1000[200:400]` 上回归至 **72.58%**（−8.5 pp）。该教训直接催生了本配方中的 `combat_temperature=0.65`、零初始化 51-bin HL-Gauss 价值头、C0 纯完整局 MC 预热及 `top_k_split(K=1)` 顶层解冻设计。
2. **Stage D 整局二元分叉 GRPO 与多世界重标注（Fork GRPO / Multi-world Relabel / Loss Probe）**：利用 Linux `CmdFork` 在不确定决策点分叉并推演至整局 `{0,1}` 终局，实测在 82%–90% 高胜率区间存在严重的统计信噪比瓶颈（即使候选动作真实差距高达 +10 pp，8 世界二元终局配对标准误仍约 **14.1 pp**，$z \approx 0.71$），98.5% 的探针组表现为 top-1 已最优或噪声打平；在其上运行软 GRPO 会退化为全局降温锐化而非发现真正更优的替代动作。因此该整局二元分叉路线已停止，单人后续若做搜索增强，建议采用短视距战斗截断 + 校准连续 `pwin` 的专家迭代（详见 `docs/reports/solo_next_steps_research.md`）。
