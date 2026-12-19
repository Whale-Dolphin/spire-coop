# M2 SpireNet v2.0 PPO Recipe Port (`Run 4`)

> **Scope**: Port of SpireNet's v2.0 PPO training recipe (`spirenet/docs/TRAINING.md`, `spirenet/py/spire/`, `S35v3-silent-hlgauss-wide-mech-v01140.json`) into M2 Multiplayer CTDE PPO (`mopd_sh/multiplayer/train/`).
> **Constraints honored**: Zero modifications to any file under `spirenet/`; all 7 components have independent CLI switches for clean ablations and dedicated unit tests; existing M1/M2 defaults remain backward-compatible.

---

## 1. Item-by-Item Comparison: SpireNet vs M2

| # | Component | SpireNet v2.0 (`spirenet/py/spire/`) | M2 Run 4 (`mopd_sh/multiplayer/train/`) | Differences & Rationale |
|---|---|---|---|---|
| **1** | **Reward shaping + linear fade** | `rewards.py`: `floor=+0.01`, `elite=+0.02`, `boss=+0.10`, `win=+1.0`, `death=-0.1`, `hp_coef=0.1` (`team_hp_fraction`), `gamma=0.9998`, `kills="counters"`, `caps_as_failure=True`. `learner.py:1059-1112`: linear fade of `floor+elite+boss` from `1.0 -> 0.25` over `shaping_fade_updates=4000`; HP potential & terminal untouched; reward `gamma=0.9998`, GAE `gamma=1.0`. | `--reward-mode spirenet` reuses `spire.rewards.RewardConfig`, `frame_facts`, and O(1) `IncrementalTeamRewardTracker.step_with_prog` (bit-identical to `episode_targets`). `compute_shaping_scale` + `apply_shaping_fade_to_rewards` scale only `r_prog = r_floor + r_elite + r_boss`. Separate `--reward-gamma 0.9998` and `--gae-gamma 1.0`. | **Shared team reward**: `spire.rewards.team_hp_fraction` already averages `clip(hp,0)/max_hp` over all seats (dead seats count `0`). **WAIT invariance**: WAIT does not advance C# SpireHost, so `r_raw = r_prog = 0.0` (cannot farm HP or progress reward). |
| **2** | **`macro_micro` GAE (`lam=0.99`)** | `rollout.py:840-1019`: `_gae_macro_micro` + `_gae_stitched` + `seat_trace_decay(lam, n_seats) = lam**(1/n_seats)`. Micro stream (`combat_id >= 0`) breaks at combat end bootstrapping `V(s_{post-combat})`. Macro stream (`combat_id < 0`) uses semi-MDP jumps over combats (`disc = gamma**(1+dist)`). | `--gae-mode macro_micro --gae-lam 0.99 --gae-gamma 1.0`. Directly imports `spire.rollout.seat_trace_decay`. Worker tracks `combat_id` unconditionally (works with any `--reward-mode`). `compute_macro_micro_gae` + `compute_macro_micro_gae_stitched` match SpireNet's backward pass identically. | **Multi-seat chronology**: All seats' combat decisions remain in ONE chronological `global_aec` micro stream (`seat_a -> seat_b -> ...`) so `WAIT` receives unbiased 1-step TD `0 + gamma*V(s_next_seat) - V(s_wait)` without inheriting teammates' PBRS/progress bias. OOC decisions across seats form the chronological macro stream with `lam_eff = lam**(1/n_seats)`. |
| **3** | **HL-Gauss 51-bin value head** | `model.py:438-442,1074-1080`, `trainstep.py:194-201`: 51 bins on `[-0.5, 2.5]`, `sigma=0.05`, `hl_gauss_probs` target projection + cross-entropy loss; `E[V] = sum(softmax(z)*centers)`. No `ValueNorm`, no `value_clip`. | `--critic-value-bins 51 --critic-value-vmin -0.5 --critic-value-vmax 2.5 --critic-value-sigma 0.05`. Directly imports `spire.model.hl_gauss_probs`. Adds dual `v_combat_dist` / `v_run_dist` heads to `CentralizedTeamCritic` (dense + packed parity `0.0`). **Mutually exclusive with `ValueNorm`**: `CentralizedTeamCritic.__init__` raises `ValueError` if both set; `train_mp_ppo.py` auto-disables `ValueNorm` when `value_bins > 0`. | **Why mutually exclusive**: `ValueNorm` dynamically rescales scalar targets to `N(0,1)`, which would invalidate HL-Gauss's fixed support `[-0.5, 2.5]` and `sigma=0.05`. **Initialization improvement**: Fresh uniform logits give `E[V_0] = +1.0` (biased!), while Gaussian log-density init `-0.5*((c-0)/0.05)^2` puts logit `-288` at `+1.2` (dead gradient!). M2 initializes with the unique **maximum-entropy exponential tilt** `b_k = alpha * c_k` (bisection-solved so `E[V_0] == 0.0` exactly while all 51 logits stay in `[-4.5, +1.0]`, enabling immediate convergence across `[-0.5, 2.5]`). |
| **4** | **Decision-kind exploration + `combat_temperature`** | `temperature.py`, `distributions.py`, `actor.py`, `trainstep.py:501-544`: `exploration_by_kind` mixes uniform `eps` only on strategic kinds (`1:0.01, 5:0.025, 6:0.025, 7:0.025, 8:0.025`), `combat_temperature` on combat (`COMBAT_KINDS`), `T=1.0` OOC. Stores `beh_temp` per step; learner recomputes exact `log q(a)` via `legal_uniform_log_probs(z/beh_temp, eps)`. Entropy & KL stay on unmixed policy. | `--policy-temp 0.5 --combat-temperature 0.5 --ooc-temperature 0.5 --vote-policy-temp 0.5 --ent-coef 0.0 --ent-coef-vote 0.0 --exploration-by-kind 1:0.01,5:0.025,6:0.025,7:0.025,8:0.025 --mp-vote-explore-eps 0.025 --mp-wait-explore-eps 0.0`. Directly reuses `spire.distributions.exploration_table`, `legal_uniform_log_probs`, and `spire.temperature.COMBAT_KINDS`. Stores exact `(behavior_temp, behavior_eps, beh_max_prob)` per step; learner achieves `ratio == 1.0`, `approx_kl == 0.0` at unchanged weights. | **Multiplayer & user-confirmed adjustments**: (a) **Uniform `T = 0.5` across combat, OOC, vote, and WAIT calibration** (`--policy-temp 0.5` ensures startup WAIT auto-calibration runs at `T = 0.5`, avoiding a `T=0.85 -> 0.5` calibration mismatch!), because student models degrade sharply under high-temperature sampling; (b) strategic & vote exploration comes strictly from `exploration_by_kind` (`0.01–0.025`) and `--mp-vote-explore-eps 0.025`, with `--ent-coef-vote 0.0` (no extra entropy pressure); (c) REST (kind 8) `eps=0.025` explores `MEND` alongside HEAL/SMITH. |
| **5** | **Confident-decision subsampling** | `learner.py:1354-1393`, `S35v3`: `confident_tau=0.9`, `confident_keep=0.2`, `confident_exempt_kinds=[1,5,6,7,8]`, `confident_unbiased_mode="ipw_value"` (`val_w = 1/keep` on kept confident rows; state-only option via `beh_max_prob`). | `--confident-tau 0.90 --confident-keep 0.20 --confident-exempt-kinds 1,5,6,7,8 --confident-unbiased-mode ipw`. `subsample_confident_items` runs after full-batch GAE/diagnostics and logs `conf_frac`, `conf_kept_frac`, `conf_n_kept`, `conf_n_dropped`. | **Multiplayer exemptions**: In addition to kinds `{1,5,6,7,8}`, M2 strictly exempts ALL multiplayer new decisions/actions: vote screens (`mp_exclusive_decision` / `is_vote_explore`), any step offering a non-WAIT MP-exclusive action (MEND, MultiplayerOnly cards, ally-targeted cards/potions), and WAIT-chosen steps. **Unbiasedness**: Applies exact Horvitz-Thompson IPW (`w = 1/keep`) to BOTH policy (`pg`, `kl`, `ent`) and critic (`vf`, `win_bce`) losses, with exact weighted microbatch gradient accumulation (`a_scale = pol_w_m / mb_pol_w_tot`, `c_scale = val_w_m / mb_val_w_tot`). |
| **6** | **Hard-case replay (`seed_replay`)** | `hard_case.py`: `LossSeedPool` (FIFO ring of recently lost normal seeds, `pool_size=512`, `max_replays=3`, `max_age_updates=3000`, `p_hard=0.25`) + `midrun_fork` (`--search` host with COW forked processes). Tracks fresh vs replay WR separately. | `--hard-case-p 0.25 --hard-case-pool-size 512 --hard-case-max-replays 3 --hard-case-max-age-updates 3000`. `MpLossSeedPool` inside workers stores `(seed, n_seats, lineup, comm_on)`, admits only fresh (`is_replay=False`) non-dropped losses, enforces `is_forbidden_mp_seed` on **both** `add()` and `sample()` (strictly blocking all eval panels, `[3_000_000, 3_010_000)`, and `[2^55, 2^61)`). Logs `fresh_wr`, `fresh_wr_s{1..4}`, `replay_wr`, `replay_wr_s{1..4}`, `replay_ep_frac`, `loss_seed_pool_size`. | **`midrun_fork` intentionally deferred**: Requires `--search` C# host (`CmdFork` + COW parked host pools), which is high-complexity and unverified for multi-seat `MultiplayerEnv` state synchronization. `seed_replay` delivers the core hard-seed curriculum with zero host protocol risk. |
| **7** | **Speedups** | `S35v3`: `ppo_epochs=1`, `minibatch=8192`, `rollout_steps=77824`, `max_staleness=1..2`, `torch.compile(dynamic=True)`, async `SegmentRing` overlapping actors & learner. | `--ppo-epochs 1 --minibatch-size 8192 --rollout-steps 77824 --max-staleness 2 --critic-unfreeze-top-k 2 --critic-backbone-lr-scale 0.3 --actor-lr-mp 1e-4` + opt-in `--compile` (default OFF, wraps learn forwards without mutating `state_dict` keys, with automatic eager fallback). | **Measured impact**: Combining `top_k=2` (`1.32x` faster learn), `ppo_epochs=1` (`2.0x`), and `confident_keep=0.20` (`~1.9x`) reduces `learn_s` by **`~5.0x`** vs Run 3 (see §3). All old configs (`epochs=2`, `mb=4096`, `rollout=32768`) remain selectable. |

---

## 2. Survey of SpireNet Multi-Seat & Migration Modules

We inspected `spirenet/py/spire/seat_switch.py`, `seat_migration.py`, `coop_migration.py`, `rollout.py`, `learner.py`, and `rewards.py` for multi-seat techniques applicable to M2:

1. **`seat_trace_decay(lam, n_seats) = lam ** (1 / n_seats)` (`rollout.py:840-844`) — DIRECTLY BORROWED**:
   - In an `n`-seat game, each controller decision advances team progress by `1/n` of a solo-equivalent decision. Raising `lam` to `1/n_seats` (`0.99 -> 0.9975` at 4 seats) keeps the effective GAE credit-assignment horizon constant across 1/2/3/4 seats. Directly imported and enabled by default in `--gae-mode macro_micro` (toggleable via `--no-seat-trace-decay`).
2. **`ent_coef_seat_scaled` (`learner.py:104-109`) — DIRECTLY BORROWED (OPT-IN)**:
   - SpireNet's multi-seat run (`l4-first`) empirically observed 4-seat sampled win rate collapse (`20% -> 5%`) while greedy rose to `60%` because `n`-seat decisions have `~n×` smaller per-decision Q-gaps, so an unscaled entropy bonus overwhelms the policy gradient on 4-seat games. Exposed as `--ent-coef-seat-scaled` (scales normal `ent_coef` by `1/n_seats`; note Run 4 starts with `--ent-coef 0.0` on normal screens and `--ent-coef-vote 0.03` on vote screens, and `--ent-coef-seat-scaled` is ready if normal entropy is ever re-enabled).
3. **`rewards.team_hp_fraction` (`rewards.py:130-141`) — DIRECTLY REUSED**:
   - Already computes the exact team mean `(1/N) * sum_s clip(hp_s, 0) / max_hp_s` (dead seats = `0`), shared across all seats.
4. **`seat_migration.py` (135 lines) & `seat_switch.py` (373 lines) — METHODOLOGY REFERENCE ONLY**:
   - `seat_migration.py` migrates a solo SpireNet (19M) checkpoint into an unrotated multi-seat layout by duplicating seat-0 embeddings/weights (`p:seat`, `cond_seats`, `in_proj` seat-indexed columns: `power_visibility`, `map_votes`, `intent_damage`, `intent_missing`, `intent_total_damage`) to seats `1..3` while preserving Adam moments.
   - `seat_switch.py` is an offline CPU diagnostic harness comparing `baseline` vs `preserve` vs `reset` Adam states across 4 frozen rollout groups after a migration.
   - **Why not ported directly**: Our `MultiSeatSpireStudent` (72.5M) already solves seat symmetry structurally via ego-frame rotation (`viewer -> seat 0`) + zero-initialized relative-seat layers (`from_solo_student`), preserving 1-seat bit-exactness with zero weight duplication. The `seat_switch.py` Adam-transfer evaluation pattern is directly echoed in our `_load_optimizer_state_compat` resume compatibility tests.
5. **`coop_migration.py` (84 lines) — ALREADY COVERED BY `MultiSeatSpireStudent`**:
   - Appends zero-init `coop_screen.weight` and `mend_target_gate` columns to SpireNet while transferring Adam moments. Our `MultiSeatSpireStudent` already has dedicated zero-init `coop_screen_emb`, `mend_tgt_proj`, `opt_vote_proj`, `tgt_role_emb`, and 4 coop summary layers.

---

## 3. Throughput Measurement & G4 Projection

### 3.1 Real Mac CPU Benchmark (72.5M Actor + 71.3M HL-Gauss 51-Bin Critic, 4-Seat Packed, `OMP_NUM_THREADS=1`)

Measured with `B=16` (3 timed full actor+critic fwd+bwd+AdamW steps after warmup):

| Critic Mode | Actor fwd+bwd (3 steps) | Critic fwd+bwd (3 steps) | Total (3 steps) | Mac `learn_rows_per_s` | Speedup vs Full Unfreeze |
|---|---:|---:|---:|---:|---:|
| `critic_unfreeze_top_k=0` (frozen backbone) | 0.432 s | 0.151 s | 0.738 s | **65.05 rows/s** | `1.64×` |
| **`critic_unfreeze_top_k=2` (Run 4)** | **0.488 s** | **0.213 s** | **0.917 s** | **52.34 rows/s** | **`1.32×` (critic `2.13×`)** |
| `critic_full_unfreeze` (Run 3 baseline) | 0.445 s | 0.453 s | 1.212 s | **39.60 rows/s** | `1.00×` |

### 3.2 Grounded G4 Projection (Anchored to Real G4 Run 3 Step 68 Telemetry)

Real G4 Run 3 baseline (`g4_outputs/mp_m2/train_mp_m2.jsonl`, step 68, `32w × 8e = 256 envs`, full critic unfreeze, `ppo_epochs=2`, `rollout_steps=32,768`, no confident subsampling):
- `roll_s = 44.1 s` → **743 rollout u/s**
- `learn_s = 103.1 s` for `65,536` row-passes → **635.6 learn rows/s**
- End-to-end: **222.4 u/s** (`learn_s` was 70% of wall time).

Projected G4 Run 4 (`rollout_steps = 77,824`, `ppo_epochs = 1`, `minibatch_size = 8,192`, `confident_tau = 0.90`, `confident_keep = 0.20` ⇒ `kept_frac ≈ 0.52`, `critic_unfreeze_top_k = 2`):

| G4 Configuration | Est. `learn_rows_per_s` | Est. `learn_s` (~40.5k kept × 1 ep) | Est. `roll_s` (77.8k rows) | Est. End-to-End `u/s` | Speedup vs Run 3 |
|---|---:|---:|---:|---:|---:|
| Run 4 Eager, `32w × 8e` (256 envs) | ~840 r/s | ~48 s | ~105 s | **~509 u/s** | `2.3×` |
| Run 4 `--compile`, `32w × 8e` (256 envs) | ~1,100 r/s | ~37 s | ~105 s | **~548 u/s** | `2.5×` |
| Run 4 `--compile`, `40w × 10e` (400 envs, sync) | ~1,100 r/s | ~37 s | ~70 s | **~727 u/s** | `3.3×` |
| Run 4 + Async Rollout/Learner Overlap (`max_staleness=2`) | ~1,100 r/s | ~37 s (hidden under roll) | ~70 s | **~1,050–1,150 u/s** | `~5.0×` |

> **Key takeaway**: Run 4 eliminates the `learn_s` bottleneck (`103s -> ~37–48s`, shrinking from 70% to ~30% of step time). Reaching `>= 1,000 u/s` synchronously requires scaling env concurrency (`40w × 10e`) + async actor/learner overlap (SpireNet's `SegmentRing` pattern, for which learner-side `--max-staleness 2` is already wired).

---

## 4. Independent Ablation Switch Reference

Every ported component defaults to backward-compatible OFF/legacy behavior and can be toggled independently:

- **Item 1 (Rewards & Fade)**: `--reward-mode spirenet`, `--spirenet-floor-reward`, `--spirenet-elite-reward`, `--spirenet-boss-reward`, `--spirenet-hp-coef`, `--reward-gamma`, `--shaping-fade-updates`, `--shaping-end-scale`, `--shaping-start-update`
- **Item 2 (`macro_micro` GAE)**: `--gae-mode macro_micro`, `--gae-gamma`, `--gae-lam`, `--gae-lam-macro`, `--no-seat-trace-decay`
- **Item 3 (HL-Gauss 51-bin Critic)**: `--critic-value-bins 51`, `--critic-value-vmin -0.5`, `--critic-value-vmax 2.5`, `--critic-value-sigma 0.05` (auto-disables `ValueNorm`)
- **Item 4 (Kind Exploration & Combat Temp)**: `--combat-temperature 0.5`, `--ooc-temperature 1.0`, `--exploration-by-kind "1:0.01,5:0.025,6:0.025,7:0.025,8:0.025"`, `--mp-vote-explore-eps 0.025`, `--mp-wait-explore-eps 0.0`, `--ent-coef-seat-scaled`
- **Item 5 (Confident Subsampling)**: `--confident-tau 0.90`, `--confident-keep 0.20`, `--confident-exempt-kinds "1,5,6,7,8"`, `--confident-unbiased-mode ipw`
- **Item 6 (Hard-Case `seed_replay`)**: `--hard-case-p 0.25`, `--hard-case-pool-size 512`, `--hard-case-max-replays 3`, `--hard-case-max-age-updates 3000`
- **Item 7 (Speedups)**: `--ppo-epochs 1`, `--minibatch-size 8192`, `--rollout-steps 77824`, `--max-staleness 2`, `--critic-unfreeze-top-k 2`, `--critic-backbone-lr-scale 0.3`, `--actor-lr-mp 1e-4`, `--compile`
- **Dual-KL Linear Warmup Ramp (`--kl-ramp-start-update S`, `--kl-ramp-updates N`)**: holds BOTH solo-subspace KL (`0 -> --kl-init-beta`) and MP-action KL (`0 -> --kl-mp-actions-beta`) strictly at `0.0` for `update < S`, then linearly ramps both to target over `N` updates and holds constant thereafter. When `S == 0` and `N == 0`, falls back to legacy `--kl-init-beta -> --kl-init-beta-end`. **Run 4 Stage 1** sets `--kl-init-beta 0.15 --kl-mp-actions-beta 0.05 --kl-ramp-start-update 100000 --kl-ramp-updates 1` so BOTH effective KL betas stay strictly `0.0` throughout Stage 1 (zero KL penalty/gradient, zero learn-time ref forward) while rollout still caches `ref_probs`/`ref_mp_mass` and logs live `no_grad` `kl0` & `kl_mp` drift; if KL is needed later, simply resume from `latest_resume_state.pt` with updated `--kl-ramp-start-update` / `--kl-ramp-updates` CLI flags.
- **MP-Action Weak KL Anchor (`--kl-mp-actions-beta`)**: default `0.0` (exact bit-skip); Run 4 Stage 1 monitors `kl_mp` under `no_grad` with effective beta `0.0` via the ramp settings above. Uses **Binary Partition Reverse-KL** `KL([p_θ(S), p_θ(M)] || [p_0(S), p_0(M)])` on mixed solo+MP screens (WAIT / MEND / ally-target / MultiplayerOnly cards) plus full-legal Reverse-KL on pure-MP vote screens (`|S| == 0`). Strictly non-negative, preserves 1-seat bit-exactness (`|M| == 0 -> 0.0`), pulls drifted total MEND/WAIT probability back toward calibrated `π0` once active, and leaves relative target choice inside `M` (e.g., healing the low-HP ally rather than uniform `1/3`) completely unconstrained.

---

## 5. Run 4 分阶段启动方案与最终 G4 启动命令

Run 4 采用**两阶段方案**：先关闭 WAIT 跑通多人协作 RL（阶段 1），待门禁确认多人胜率不退化且协作行为改善后，再从阶段 1 产出的 ckpt 续训并开启 WAIT（阶段 2）。

### 5.1 阶段 1 最终 G4 启动命令（WAIT 关闭，全程 KL=0 只做 `kl0`/`kl_mp` 监测）

```bash
WANDB_MODE=disabled OMP_NUM_THREADS=1 \
python3 \
  infra/g4/mp_m2_boot.py \
  --session <G4_SESSION_NAME> \
  --m1-ckpt-name mp_student_ema_4.0M_bf16.pt \
  --workers 32 --envs-per-worker 8 \
  --seat-choices 1,2,3,4 --seat-probs 0.10,0.30,0.30,0.30 \
  --comm-on-prob 0.75 --ascension 10 --flags 15131 --max-host-steps 8000 \
  --reward-mode spirenet \
  --spirenet-floor-reward 0.01 --spirenet-elite-reward 0.02 --spirenet-boss-reward 0.10 \
  --spirenet-hp-coef 0.10 --reward-gamma 0.9998 \
  --shaping-fade-updates 4000 --shaping-end-scale 0.25 \
  --win-reward 1.0 --loss-reward -0.1 --step-cap-as-loss \
  --gae-mode macro_micro --gae-gamma 1.0 --gae-lam 0.99 \
  --critic-init-from-student --critic-freeze-backbone \
  --critic-unfreeze-top-k 2 --critic-backbone-lr-scale 0.3 \
  --critic-value-bins 51 --critic-value-vmin -0.5 --critic-value-vmax 2.5 --critic-value-sigma 0.05 \
  --value-warmup-steps 10 --value-warmup-max-steps 20 --value-warmup-ev-threshold 0.45 \
  --value-warmup-rollout-mode episode --value-warmup-batch-steps 16384 --value-warmup-epochs 2 --value-warmup-lr 3e-4 \
  --policy-temp 0.5 --combat-temperature 0.5 --ooc-temperature 0.5 --vote-policy-temp 0.5 \
  --exploration-by-kind "1:0.01,5:0.025,6:0.025,7:0.025,8:0.025" \
  --mp-vote-explore-eps 0.025 \
  --confident-tau 0.90 --confident-keep 0.20 --confident-exempt-kinds "1,5,6,7,8" --confident-unbiased-mode ipw \
  --hard-case-p 0.25 --hard-case-pool-size 512 --hard-case-max-replays 3 --hard-case-max-age-updates 3000 \
  --target-urows 8000000 --milestone-urows 1000000 \
  --rollout-steps 77824 --rollout-mode segment --minibatch-size 8192 --micro-bs 512 --ppo-epochs 1 \
  --max-staleness 2 \
  --actor-lr 1e-5 --actor-lr-mp 1e-4 --critic-lr 1e-4 \
  --clip-eps 0.1 --kl-init-beta 0.15 --kl-mp-actions-beta 0.05 \
  --kl-ramp-start-update 100000 --kl-ramp-updates 1 \
  --ent-coef 0.0 --ent-coef-vote 0.0 \
  --no-milestone-eval
```
*(Note: `--kl-init-beta 0.15 --kl-mp-actions-beta 0.05 --kl-ramp-start-update 100000 --kl-ramp-updates 1` 的实际效果是**整个阶段 1 两个 KL 有效系数严格为 `0`（不施加任何 KL 惩罚/梯度、不预设升温时间表、learn 侧零额外 ref 前向）**，同时 rollout 照常缓存 `ref_probs`/`ref_mp_mass` 并在日志中用 `no_grad` 持续记录 `kl0` 和 `kl_mp` 用于观察漂移。后续若根据阶段 1 结果决定需要加 KL，只需从 `latest_resume_state.pt` 续训并修改 CLI 的 `--kl-ramp-start-update` 与 `--kl-ramp-updates`（按当前 CLI 与持久化 `step` 实时计算，且锚定对象仍是原始 M1 4M $\pi_0$）。可在 eager 模式下验证前 1–2 步后再按需添加 `--compile`。)*

### 5.2 阶段 2：何时开启 WAIT 与续训启动方式

1. **阶段 2 准入门禁（何时开 WAIT）**：
   - 阶段 1 milestone 门禁评测（`eval_mp_batched.py`，200 局配对 McNemar）需同时满足：
     1. **多人胜率不退化**：`s1 / s2 / s3 / s4` 相对 M1 4M init 均无显著退化，整体维持或提升；
     2. **行为指标改善**：协作指标相对 init 明确改善（如 `pre_vuln_attack_waste_rate` 下降、`fresh_vuln/weak_play_rate` 提升、`team_buff_target_valid_rate` 提升、`mend_target_hp_mean` 偏向残血队友等）。
2. **阶段 2 启动方式（从阶段 1 ckpt 续训并开启 WAIT 标定）**：
   - 取阶段 1 通过门禁的 EMA milestone ckpt（例如 `$REMOTE_BASE/outputs/mp_m2/ckpts/mp_ppo_student_ema_<X>.0M_bf16.pt`），先备份/清理旧 `latest_resume_state.pt`（或使用独立输出目录），**用 `--remote-init-ckpt <STAGE1_EMA_CKPT>` 作为初始化权重续训**（不要直接复用阶段 1 无 WAIT 的 `latest_resume_state.pt`，因为开启 WAIT 后需要基于阶段 1 冻结策略重新做 WAIT 偏置标定与构造含 WAIT 的 $\pi_0$）。
   - 在阶段 1 命令基础上替换 `--m1-ckpt-name ...` 为 `--remote-init-ckpt <STAGE1_EMA_CKPT>`，并追加 WAIT 标定参数：
     ```bash
     --remote-init-ckpt /content/spire_coop/outputs/mp_m2/ckpts/mp_ppo_student_ema_<X>.0M_bf16.pt \
     --enable-wait --wait-target-prob 0.025 --wait-fallback-bias -4.0
     ```
     （因 `--policy-temp 0.5` 与 `--combat-temperature 0.5` 一致，启动期会自动在 $T=0.5$ 下将初始 `p(WAIT)` 中位数标定至 `2.5%`；若阶段 2 出现 WAIT 漂移，可将 `--kl-mp-actions-beta` 设为 `0.05` 止损。）

---

## 6. Run 4 阶段 1 前 20 步监控清单（Monitoring Checklist）

### 6.1 启动期（V0 之前与 V0 阶段）

| 指标 / 日志项 | 正常范围 | 异常信号 / 排查动作 |
|---|---|---|
| 初始化配置确认 | `enable_wait=False`，`kl=ramp(S=100000,N=1,solo=0->0.15,mp=0->0.05)`（全程 KL=0 仅监测），`policy_temp=0.5`（阶段 1 **无** WAIT 标定步骤） | 若日志出现 `WAIT CALIBRATION` 或 `enable_wait=True`，立即核对启动参数。 |
| Critic 初始化日志 | `value_head=hl_gauss=51@[-0.5,2.5]/sig=0.05`，自动关闭 `ValueNorm`，`unfreeze_top_k=2`（`bb_train ≈ 18.9M`） | 若看到 `value_norm=True` 与 `hl_gauss` 共存，立即中止（代码应自动禁用）。 |
| V0 `vf_loss`（51-bin HL-Gauss CE） | step 1 起始约 `3.1–3.8` nats（最大熵倾斜先验），V0 结束（step 10–20）降至 **`1.4–2.2` nats** | 若卡在 `> 3.5` 不降，检查 `critic_lr` / `returns` 是否超出 `[-0.5, 2.5]` 截断（SpireNet 回报范围约 `[-0.1, 2.2]`）。 |
| V0 `ev_pre` / `ev_post` & `auroc` | `ev_pre` 从 `~0.0` 升至 **`>= 0.45`**（通常 10–15 步过门禁），`auroc >= 0.72` | 若 20 步 `ev_pre < 0.25`，检查是否出现大量 `STEP_CAP` 或非正常截断。 |
| V0 训练期 `fresh_wr_s{1..4}` | 在 `T=0.5` 下应显著高于 Run 1/2（`T=0.85`）：预期 **`s1: 72–80%`、`s2: 35–48%`、`s3: 32–45%`、`s4: 45–60%`** | 若 `s2/s4 < 20%`，优先核对是否真的生效了 `T=0.5`（而不是 `0.85`/`1.5`）及 CycleBan 配置。 |

### 6.2 PPO 前 20 步核心指标（阶段 1，每步 `77,824` 行，前 20 步 ≈ `1.56M` 行）

*(注：阶段 1 关闭 WAIT，不看 `wait_rate_legal` / `wait_logit_bias`；全程 `kl_beta_eff=0`、`kl_mp_beta_eff=0`，仅通过 `kl0` / `kl_mp` 观测漂移。)*

| 指标 | JSONL 字段 | 正常范围（前 20 步） | 警戒 / 说明 |
|---|---|---|---|
| **HL-Gauss `vf_loss` (CE)** | `vf_loss` | **`1.3 – 2.2` nats**，随步数平稳缓降（比标量 SmoothL1 的 `~0.01` 数值大 2 个数量级，属交叉熵正常量纲） | 持续上升 `> 2.6` 或出现 `NaN`；若降至 `< 0.4` 警惕过拟合。 |
| **Critic EV** | `ev_batch` | **`0.55 – 0.85`**（`macro_micro` + HL-Gauss 下略低于 `global_aec` 标量 `0.85` 属正常，因为 OOC 跨越整场战斗方差更大） | 连续 5 步 `< 0.35` 或骤降 `< 0.1`。 |
| **高置信抽样保留率** | `conf_kept_frac` / `conf_frac` | 在 `T=0.5, tau=0.90, keep=0.20` 下：`conf_frac ≈ 0.55–0.70`，**`conf_kept_frac ≈ 0.45 – 0.62`**（战略类 + MP 新动作豁免占 ~15–20%） | `< 0.25`（几乎全是必选动作被丢）或 `> 0.90`（`T` 过高导致无高置信决策，subsampling 失效）。 |
| **Shaping 衰减系数** | `shaping_scale` | step 1 = `1.0000`，每步精确下降 `0.75 / 4000 = 0.0001875`；step 20 ≈ **`0.9964`** | 若始终停在 `1.0` 未下降，说明 `--shaping-fade-updates` 未生效。 |
| **新鲜局 vs 重放局胜率** | `fresh_wr`, `fresh_wr_s{1..4}` vs `replay_wr`, `replay_wr_s{1..4}` | `fresh_wr` 随训练稳步维持或上升（总计 **`42–55%`**）；`replay_wr` 起步显著低于 `fresh_wr`（约 **`5–25%`**，因全是近期输局），后随策略改进缓慢回升；`replay_ep_frac` 约 **`0.20–0.25`**，`loss_seed_pool_size` 逐步增长至上限 `512 × n_workers` | 若 `replay_ep_frac == 0`（池未进样）；或 `fresh_wr` 连续 10 步系统性下跌超过 `5pp`。 |
| **MEND 率（仅观察项）** | 1M milestone `eval_mp_batched.py` summary `mend_rate` / `mend_target_hp_mean` | 在 `ent_coef=0` + `ent_coef_vote=0` 下，预期维持在 **`3 – 12%`**（M1 init 为 ~5%）且目标队友偏向残血（`mend_target_hp_mean < 0.60`） | **仅作观察项，不作为回滚条件**；若 1M 门禁漂移 `> 15%` 或频繁治疗满血队友，记录并在评估时决定是否启用 `--kl-mp-actions-beta 0.05` 止损。 |
| **无 KL 漂移监测与步长健康** | `kl_beta_eff`, `kl_mp_beta_eff`, `kl_init`, `kl_mp`, `approx_kl`, `clipfrac`, `adv_raw_mean` | 全程 `kl_beta_eff=0.0`、`kl_mp_beta_eff=0.0`；**无 KL 约束下 `kl0` (`kl_init`) 与 `kl_mp` 自然增长属正常**（用于评估是否需要在后续 resume 时加 KL）；单步步长保持健康：`approx_kl: 0.001–0.008`、`clipfrac: 1%–8%`、`abs(adv_raw_mean) < 0.05` | `kl_beta_eff != 0` 或 `kl_mp_beta_eff != 0`（参数误配）；`kl0`/`kl_mp` 恒等于 `0.0`（缓存/监测未生效）；或 `approx_kl > 0.020` 频繁降 LR、`clipfrac > 15%`。 |
| **数据新鲜度与座位均衡** | `policy_lag_p90`, `stale_dropped_steps`, `seat_hist` | 同步段式下 `policy_lag_p90 == 0`、`stale_dropped_steps == 0`；`seat_hist` 中 `s1:s2:s3:s4` 步数比约 `1:3:5:7`（与局数 `10:30:30:30` × 局步数正相关） | 任意座位数为 `0` 或 `episodes_dropped / episodes_completed > 2%`。 |
| **吞吐与资源** | `step_ups`, `learn_rows_per_s`, `ram_gb` | `32w × 8e`：`learn_rows_per_s ≈ 800–1,150 r/s`，`step_ups ≈ 450–600 u/s`，`ram_gb < 130 GB` | `step_ups < 250 u/s` 或 `ram_gb > 150 GB`（及时减少 `--envs-per-worker`）。 |

### 6.3 阶段 1 明确回滚 / 止损条件（1M Milestone = 约第 13 步）

1. **1M 门禁评测（`eval_mp_batched.py`，200 局配对 McNemar）**：
   - 若 `s1` 相对 M1 4M init（78%）下降 **≥ 3pp**（即 `≤ 75%`），或 `s2`/`s4` 合并胜率显著下降（p < 0.05）→ **立即停训诊断**。
   - *(注：MEND 率变化仅作观察项，不单独触发回滚。)*
2. **前 10 步训练期硬停信号**：
   - `fresh_wr_s1` 跌破 `65%` 或 `fresh_wr_s4` 跌破 `30%`（排除初始噪声，至少满 100 局后判定）；
   - `ev_batch < 0.20` 连续 5 步，或 `vf_loss` 连续发散 `> 3.0`。

