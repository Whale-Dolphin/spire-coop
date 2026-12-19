# M2 多人 CTDE PPO 上机清单（Colab G4）

> **约束**：仅挂已有 G4 会话（`--session`）；**不启动 CU guard、不查余额底线、不释放会话**（由外部 guard 负责）；全程 `WANDB_MODE=disabled`；严禁 `.pt` 进入 git 或 tar 包；严禁使用 `3000000` 段、`blind1000`/`dev1000` 或 `[2^60, 2^61)` 评测面板训练。

---

## 1. 需要上传的文件与 MD5 校验

`g4_mp_m2_boot.py` 自动执行 `pack_mp_g4.sh` 生成 `/tmp/mp_m2_g4_code.tar.gz`（**0 个 `.pt`/`.e2ew`**，含全部 19 个 M2/评测模块、SpireHost Linux release、vocab/catalog 与 s1–s4 + picks 排除面板，共 1,475 文件、约 12 MB）并 SHA-256 分片上传校验。

| 类别 | 本地路径（相对 `spirenet_research/`） | 大小 (B) | MD5 |
|---|---|---:|---|
| 打包 & 启动 | `mopd_sh/multiplayer/pack_mp_g4.sh` | 3,402 | `7fd5ccac5c0641329287fe1b3e7ebcad` |
| 打包 & 启动 | `mopd_sh/multiplayer/setup_mp_g4_linux.sh` | 1,816 | `9205938db7f803d351cd39f670510389` |
| 打包 & 启动 | `mopd_sh/multiplayer/g4_mp_m2_boot.py` | 59,321 | `15a0e31962646ef63d381c4027201777` |
| 环境 & 词表 | `mopd_sh/multiplayer/mp_env.py` | 89,394 | `ee07b2e6e3c1dcd17b00858492dd6dbf` |
| 环境 & 词表 | `mopd_sh/multiplayer/mp_coop_catalog.py` | 14,216 | `3415947d5f11c4ef1a5f520d0e1c7aef` |
| 评测 & 门禁 | `mopd_sh/multiplayer/eval_mp_zeroshot.py` | 95,840 | `744bf19fb8ca7272b7b8031fc7340886` |
| 评测 & 门禁 | `mopd_sh/multiplayer/eval_mp_m2_gate.py` | 57,705 | `94c8930a19b28be415f3e94907353839` |
| 评测 & 门禁 | `mopd_sh/multiplayer/compare_mp_mcnemar.py` | 13,299 | `62695ce1d08c6677785b174c37ad6d32` |
| M2 核心训练 | `mopd_sh/multiplayer/train/mp_student.py` | 102,106 | `3b3fdde90dd68b1dab9783b6565175d1` |
| M2 核心训练 | `mopd_sh/multiplayer/train/mp_packed_student.py` | 15,740 | `bb2b18764c5ed42c90bb68d4c82ac2e8` |
| M2 核心训练 | `mopd_sh/multiplayer/train/mp_env_adapter.py` | 90,726 | `28632916b404638cc54b670595df9985` |
| M2 核心训练 | `mopd_sh/multiplayer/train/mp_rollout.py` | 71,244 | `43ec61b1fef24bb1a49a7b684e011dfa` |
| M2 核心训练 | `mopd_sh/multiplayer/train/mp_ppo.py` | 16,945 | `0830a92129781737efd11fdfda063059` |
| M2 核心训练 | `mopd_sh/multiplayer/train/mp_ppo_pool.py` | 65,825 | `52b7307d208cdf7a0ffc909abf61af03` |
| M2 核心训练 | `mopd_sh/multiplayer/train/train_mp_ppo.py` | 98,757 | `e78363ae5b86fd4aa479101303c15357` |
| M1 兼容复用 | `mopd_sh/multiplayer/train/mp_env_pool.py` | 57,155 | `30c7cee3ea40fa5e036fad04a4c816e8` |
| M1 兼容复用 | `mopd_sh/multiplayer/train/train_mp_mopd.py` | 57,631 | `b56b6ba138ed217cf90d29d44825b27c` |
| M1 兼容复用 | `mopd_sh/multiplayer/train/mp_m1_loss.py` | 9,820 | `0d83a0b0e95f953f71a0bd5a8e83e138` |
| 权重（按需上传） | `mopd_sh/g4_outputs/plan2_b2f40/ckpts/spire_student_ema_12.3M_bf16.pt` | 141,630,447 | `61187153afca789cbd2017cb7d9111ff` |

- **G4 远端 M1 权重位置**：`${SPIRE_COOP_REMOTE_BASE:-/content/spire_coop}/outputs/mp_m1/ckpts/<M1_CKPT_FILE>`（上机前先 `ls -lh ${SPIRE_COOP_REMOTE_BASE:-/content/spire_coop}/outputs/mp_m1/ckpts/` 确认实际文件名，例如 `mp_student_ema_final_bf16.pt` 或最高里程碑）。
- **单人 B2 权重**：若 G4 上尚无，通过 `--fcp-b2-ckpt <Mac本地路径>` 自动上传至 `${SPIRE_COOP_REMOTE_BASE:-/content/spire_coop}/outputs/mp_m2/ckpts/spire_student_ema_12.3M_bf16.pt`，供 FCP 永久池与 ZSC 评测复用；若 G4 已有，直接传 `/content/...` 路径跳过上传。

---

## 2. 启动命令（从 Mac 挂已有 G4 会话）

先替换 `<G4_SESSION>` 与 `<M1_CKPT_FILE>`，建议启动前加 `--dry-run` 复核一遍：

```bash
WANDB_MODE=disabled WANDB_DISABLED=true OMP_NUM_THREADS=1 \
python3 \
  infra/g4/mp_m2_boot.py \
  --session <G4_SESSION> \
  --m1-ckpt-name <M1_CKPT_FILE> \
  --fcp-b2-ckpt <LOCAL_CKPT_PATH> \
  --fcp-m2-milestones-urows 1000000,3500000,6500000 \
  --workers 32 --envs-per-worker 8 \
  --seat-choices 1,2,3,4 --seat-probs 0.10,0.30,0.30,0.30 \
  --comm-on-prob 0.75 \
  --reward-mode dense_pbrs --pbrs-c-combat 0.01 --pbrs-hp-coef 0.1 \
  --pbrs-elite-bonus 0.02 --pbrs-boss-bonus 0.10 \
  --win-reward 1.0 --loss-reward -0.1 \
  --gae-mode per_seat --gamma 0.9998 --gae-lam 0.95 \
  --policy-temp 0.85 --vote-policy-temp 1.5 \
  --ent-coef 0.002 --ent-coef-vote 0.04 \
  --kl-init-beta 0.15 --kl-init-beta-end 0.05 \
  --actor-lr 1e-5 --critic-lr 1e-4 --clip-eps 0.1 \
  --critic-init-from-student --critic-backbone-lr-scale 0.1 \
  --enable-wait --wait-target-prob 0.025 --wait-fallback-bias -4.0 \
  --wait-calib-samples 128 --wait-calib-max-rounds 80 \
  --aux-impatient-prob 0.15 --aux-biased-prob 0.10 --aux-old-ckpt-prob 0.25 \
  --aux-eps-prob 0.10 --aux-subopt-prob 0.05 --naht-random-k \
  --old-ckpt-pool-size 4 --old-ckpt-snapshot-interval 10 \
  --value-warmup-steps 20 --value-warmup-max-steps 60 --value-warmup-ev-threshold 0.45 \
  --target-urows 8000000 --milestone-urows 2000000 \
  --rollout-steps 16384 --minibatch-size 2048 --micro-bs 128 --ppo-epochs 2 \
  --eval-run-impatient
```

> 若从单人 B2 起步而非 M1：去掉 `--m1-ckpt-name`，改用 `--init-ckpt .../spire_student_ema_12.3M_bf16.pt`（或 `--remote-init-ckpt /content/...`）。  
> `global_aec` 消融仅需将 `--gae-mode per_seat` 改为 `--gae-mode global_aec`。

---

## 3. 前 25 步重点监控指标与正常范围

日志路径：`${SPIRE_COOP_REMOTE_BASE:-/content/spire_coop}/outputs/mp_m2/train_mp_m2.jsonl`（同步到 Mac `mopd_sh/g4_outputs/mp_m2/`）、`wait_calibration.json`、`v0_warmup_summary.json`、`throughput_check.json`（step 10→25 自动产出）。

| 阶段 / 指标 | JSONL / 报告字段 | 正常范围 | 异常警示线 |
|---|---|---|---|
| **WAIT 启动标定** | `wait_calibration.json`: `calibrated`, `post_p_wait_median`, `bias` | `calibrated=true`，中位数 `0.020–0.030`，`bias ∈ [-5.0, -0.5]` | `calibrated=false` 退回 `-4.0` 或中位数 `> 0.05` |
| **V0 价值预热 EV** | `phase=v0`: `ev_pre`, `ev_post`, `auroc` | 20–60 步内 `ev_pre` 单调上升至 `≥ 0.45`（`auroc ≥ 0.72`） | 60 步满仍 `ev_pre < 0.25` 或剧烈震荡 `< 0` |
| **PPO Critic EV** | `phase=ppo`: `ev_batch`, `value_norm_std` | 稳定在 `0.40–0.75`，`value_norm_std` 平稳收敛（`0.15–0.80`） | 连续 5 步 `< 0.20` 或 `std` 爆炸 |
| **单人子空间 KL** | `kl_init`（锚定 $\pi_0$） | 前 25 步缓慢爬升至 `0.005–0.08`（`kl_beta` 从 `0.15` 线性缓降） | 前 25 步冲破 `> 0.15` 或持续为 `0.0`（actor 未更新） |
| **单步 Approx-KL** | `approx_kl`, `early_stopped`, `lr_mult` | `0.001–0.012`，`lr_mult ≈ 1.0`，偶发早停 | 连续 5 步触发 `early_stopped=true` 或 `lr_mult` 跌至 `0.25` |
| **PPO Clip 比例** | `clipfrac` | `0.02–0.18`（2%–18%） | 持续 `> 0.30`（步子过大）或 `< 0.005`（几乎不动） |
| **WAIT 使用率** | `wait_rate_legal`（占合法步）, `wait_logit_bias` | 起步 `1.5%–4.5%`，稳定后 `1%–10%` | 飙升至 `> 15%`（刷 WAIT）或 10 步内坍缩到 `< 0.1%` |
| **投票探索 & 撞车率** | `entropy_vote`（训练）；`evals/gate_*.json`: `treasure_collision_rate` | `entropy_vote > entropy`（明显高于普通页）；2M 门禁撞车率较 baseline 下降（目标 `< 35%`） | 撞车率不降反升（`> 55%`）或 `entropy_vote` 塌缩 `< 0.2` |
| **稳态吞吐** | `step_ups` / `throughput_check.json`: `steady_ups` | G4（32w×8e, bf16+packed）：`600–1,400 u/s`（约 1.5–3.5h / 8M） | 稳态 `< 250 u/s` 或 RAM `> 125 GB` |
| **掉局率** | `episodes_dropped / (episodes_completed + episodes_dropped)` | `< 1.0%` | `> 2.0%`（SpireHost 异常/超时） |

---

## 4. 回滚与止损条件

触发以下**任一条**立即停止 `train_mp_ppo.py`（`SIGTERM` 触发安全落盘 `latest_resume_state.pt`，**不要释放 G4 会话**）并回滚到前一稳定版本：

1. **数值/进程故障**：出现 `crash.json`（NaN/Inf loss 或 grad）、worker 连续重启、或掉局率持续 `> 2.0%`。
2. **策略漂移失控**：前 25 步内 `kl_init > 0.20` 且持续上升，或 `clipfrac > 0.35` 且 `lr_mult` 已跌到 `0.25` 仍频繁 `KL_EARLY_STOP` -> 调高 `--kl-init-beta 0.20` 或减半 `--actor-lr 5e-6` 后从 `m1_final` 重启。
3. **WAIT 崩溃或刷分**：`wait_rate_legal > 20%`（异常刷 WAIT）或与 `impatient_no_wait` 搭档胜率暴跌 `delta_vs_self_pp < -5.0 pp` -> 检查 `wait_productive_rate` 与 `aux_impatient_prob`（提至 `0.20`），必要时临时关闭 `--enable-wait`。
4. **2M 里程碑门禁失败（`eval_mp_m2_gate.py`）**：
   - 任一 cell `error_rate > 2.0%`；
   - 单人 `s1` 相对 baseline 下跌 `> 2.0 pp`（且 McNemar $p < 0.05$）；
   - 多人（s2–s4）聚合胜率较 baseline 下跌 `> 3.5 pp`（且 McNemar $p < 0.05$），或 `comm_on` 显著差于 `comm_off`；
   - **动作**：保留 `evals/gate_*.md` 与 `train_mp_m2.jsonl` 排障，对外继续使用上一通过门禁的 milestone（或 `m1_final`），不晋级该 ckpt。

---

## 5. 已知延后 TODO

- **[P2 延后] `mp_student.py:797-801` (`coop_screen_emb`) 缺少 `(n_seats > 1)` 门控**：1 座位帧含 `Ent.SEAT` 行，混合 batch 或 `wait_legal=False` 路径下与 `_is_solo_fast_path` 存在 `max_diff ≈ 0.078` logits 差异。因 M1/B2 训练时即无此门控，为避免干扰当前 Run 1 诊断对照基线，本次暂不修改；待后续从头重训或明确对齐 `s1` 快速路径时再补加。
