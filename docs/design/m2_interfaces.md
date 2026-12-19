# M2 Multi-Seat CTDE PPO Three-Way Interface Contract (A / B / C)

> **Purpose**: Single source of truth for parallel development of M2 CTDE PPO across sessions **A** (Core Trainer), **B** (G4 Boot & Eval), and **C** (WAIT / CycleBan / Aux AI / Old Ckpt Pool).
> **Date**: 2026-12-09
> **Status**: Active contract (A owns trainer & interfaces; B and C align directly to the signatures below).

---

## 1. File Ownership (Zero Cross-Edits)

| Session | Owned Files | Must NOT Edit |
|---|---|---|
| **A** (Core M2 Trainer) | `mopd_sh/multiplayer/train/M2_INTERFACES.md`<br>`mopd_sh/multiplayer/train/mp_env_adapter.py`<br>`mopd_sh/multiplayer/train/mp_packed_student.py`<br>`mopd_sh/multiplayer/train/mp_ppo.py`<br>`mopd_sh/multiplayer/train/mp_ppo_pool.py`<br>`mopd_sh/multiplayer/train/train_mp_ppo.py`<br>`mopd_sh/multiplayer/train/test_mp_m2_readiness.py` | B's files (`g4_mp_m2_boot.py`, `eval_mp_zeroshot.py`, `compare_mp_mcnemar.py`, `panels/`)<br>C's files (`mp_rollout.py`, `mp_env_pool.py`) |
| **B** (G4 Boot & Eval) | `mopd_sh/multiplayer/g4_mp_m2_boot.py`<br>`mopd_sh/multiplayer/eval_mp_zeroshot.py`<br>`mopd_sh/multiplayer/compare_mp_mcnemar.py`<br>`mopd_sh/multiplayer/panels/*`<br>`mopd_sh/multiplayer/pack_mp_g4.sh` (add A/C files below)<br>`mopd_sh/multiplayer/setup_mp_g4_linux.sh` | A's files, C's files |
| **C** (WAIT / CycleBan / Aux AI / Old Pool) | `mopd_sh/multiplayer/train/mp_rollout.py`<br>`mopd_sh/multiplayer/train/mp_env_pool.py`<br>(optional new helper e.g. `mp_old_ckpt_pool.py`) | A's files, B's files |

> **Note for B (`pack_mp_g4.sh` & `setup_mp_g4_linux.sh`)**:
> M2 imports:
> - `mopd_sh/multiplayer/train/mp_ppo_pool.py`
> - `mopd_sh/rl_finetune/ppo_math.py`
> Please include both in `pack_mp_g4.sh` and add `$BASE/mopd_sh/rl_finetune` to `PYTHONPATH` in `g4_mp_m2_boot.py` and `setup_mp_g4_linux.sh`.

---

## 2. A → B Interface: `train_mp_ppo.py` CLI, Outputs & Checkpoints

### 2.1 Entrypoint & Environment
```bash
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export PYTHONPATH="$BASE/mopd_sh/multiplayer/train:$BASE/mopd_sh/multiplayer:$BASE/mopd_sh/rl_finetune:$BASE/mopd_sh/feature_redesign:$BASE/mopd_sh/g4_opt:$BASE/mopd_sh:$BASE/spirenet/py:$BASE/ppo_py"
python3 -u "$BASE/mopd_sh/multiplayer/train/train_mp_ppo.py" [OPTIONS]
```

### 2.2 Complete CLI Arguments & Defaults

#### Paths & Checkpoints
| Flag | Type | Default | Notes |
|---|---|---|---|
| `--smoke` | flag | `False` | Legacy CPU synthetic smoke test (preserved for `test_mp_train.py`) |
| `--student-ckpt` | `str` | `mopd_sh/g4_outputs/plan2_b2f40/ckpts/spire_student_ema_12.3M_bf16.pt` | Accepts BOTH solo `spire_e2e_student/1` (B2/41M/36M) AND M1 `mp_spire_student/1` |
| `--student-weights` | `str` | `"auto"` | `"auto"` \| `"state_dict"` \| `"ema"` \| `"model"` |
| `--resume-ckpt` | `str` | `""` | Path to `latest_resume_state.pt` (`mp_m2_resume/1`); auto-resumes phase (V0 or PPO), weights, critic, optimizers, counters |
| `--vocab-dir` | `Path` | `spirenet/host/vocab` | `vocab.json` + `catalog.json` |
| `--panel-dir` | `str` | `spirenet/eval/panels` | Used for seed exclusion (also auto-excludes `mopd_sh/panels`, `mopd_sh/multiplayer/panels`, `[2^55, 2^61)`, `[3_000_000, 3_010_000)`) |
| `--host-cmd` | `str` | `run_spirehost_mac.sh` | On G4 Linux pass `$BASE/mopd_sh/run_spirehost_linux.sh` |
| `--out-dir` | `str` | `mopd_sh/g4_outputs/mp_m2` | All logs & `ckpts/` written here |
| `--pid-file` | `str` | `""` | Optional PID file written on startup |

#### Rollout Pool & Environment Mix
| Flag | Type | Default | Notes |
|---|---|---|---|
| `--workers` | `int` | `32` | Multiprocess worker count (Mac smoke: `<= 2`) |
| `--envs-per-worker` | `int` | `8` | `MultiplayerEnv` instances per worker (G4: `32x8=256`; Mac smoke: `1-2`) |
| `--max-workers-per-batch` | `int` | `0` | `0` = drain all ready workers |
| `--stagger-sec` | `float` | `0.15` | Worker/host startup stagger |
| `--worker-timeout-sec` | `float` | `240.0` | Crash-detector IPC timeout |
| `--seat-choices` | `str` | `"1,2,3,4"` | Comma-separated seat counts |
| `--seat-probs` | `str` | `"0.10,0.30,0.30,0.30"` | 10% solo anti-forgetting + 30%/30%/30% for 2/3/4 seats |
| `--comm-on-prob` | `float` | `0.75` | 75% comm ON / 25% comm OFF on multi-seat games |
| `--ascension` | `int` | `10` | Ascension level |
| `--flags` | `int` | `15131` | SpireHost reset flags |
| `--max-host-steps` | `int` | `8000` | Per-episode host step cap |
| `--no-cycle-ban` | flag | `False` | Default ON (per-seat `CycleBan`) |
| `--no-skip-forced` | flag | `False` | Default ON (auto-step forced single-legal-action frames) |

#### Full-Team Reward
| Flag | Type | Default | Notes |
|---|---|---|---|
| `--reward-mode` | `str` | `"terminal"` | `"terminal"` (full-team terminal win/loss only) \| `"dense"` (`IncrementalTeamRewardTracker`) |
| `--win-reward` | `float` | `1.0` | Terminal team win reward |
| `--loss-reward` | `float` | `-1.0` | Terminal team loss reward |
| `--step-cap-as-loss` | flag | `False` | If set, `STEP_CAP` gets `loss_reward` (`terminated=True`); default False bootstraps `V(last)` |

#### Phase M2-V0: Value Warmup (Actor Frozen)
| Flag | Type | Default | Notes |
|---|---|---|---|
| `--value-warmup-steps` | `int` | `20` | Minimum critic-only updates before EV gate can exit (`0` skips warmup) |
| `--value-warmup-max-steps` | `int` | `60` | Hard cap on warmup updates (prevents stall if EV plateaus) |
| `--value-warmup-ev-threshold` | `float` | `0.45` | EV gate (`ev_batch >= threshold`) to transition from V0 → PPO |
| `--value-warmup-batch-steps` | `int` | `8192` | Steps collected per V0 warmup update |
| `--value-warmup-epochs` | `int` | `2` | Critic epochs per V0 warmup batch |
| `--value-warmup-lr` | `float` | `3e-4` | Critic AdamW LR during V0 warmup |

#### Phase M2-PPO: CTDE PPO + Initial Policy KL Anchor (Single-Player v2 Stable Defaults)
| Flag | Type | Default | Notes |
|---|---|---|---|
| `--target-urows` | `int` | `8_000_000` | Total PPO decision steps (after V0 warmup) |
| `--max-steps` | `int` | `0` | If `> 0`, cap PPO updates in this invocation (for smoke/resume tests) |
| `--rollout-steps` | `int` | `16_384` | Decision steps collected per PPO rollout window |
| `--minibatch-size` | `int` | `2048` | PPO minibatch size (with gradient accumulation over `--micro-bs`) |
| `--micro-bs` | `int` | `128` | GPU micro-batch size |
| `--ppo-epochs` | `int` | `2` | PPO epochs per rollout |
| `--actor-lr` | `float` | `1e-5` | Single-player v2 stable actor LR |
| `--actor-lr-new` | `float` | `0.0` | If `> 0`, differential LR for new multi-seat params (`student.mp_parameters()`) |
| `--actor-lr-min-ratio` | `float` | `0.2` | Cosine decay floor for actor LR |
| `--critic-lr` | `float` | `1e-4` | Critic LR during PPO |
| `--critic-lr-min-ratio` | `float` | `0.2` | Cosine decay floor for critic LR |
| `--warmup-frac` | `float` | `0.05` | LR warmup fraction (capped at 200 opt steps when `--lr-warmup-steps=-1`) |
| `--lr-warmup-steps` | `int` | `-1` | If `>= 0`, explicit LR warmup optimizer steps (`0` disables warmup) |
| `--weight-decay` | `float` | `0.0` | AdamW weight decay |
| `--ema-decay` | `float` | `0.995` | Actor EMA decay (`ema_update_foreach`) |
| `--gamma` | `float` | `0.9998` | Per-seat GAE discount |
| `--gae-lam` | `float` | `0.95` | Per-seat GAE lambda |
| `--clip-eps` | `float` | `0.1` | Single-player v2 stable PPO clip epsilon |
| `--kl-init-beta` | `float` | `0.2` | Single-player v2 stable Reverse-KL anchor $\beta \cdot \text{KL}(\pi_\theta \| \pi_0)$ |
| `--vf-coef` | `float` | `0.5` | Critic value loss weight |
| `--win-bce-coef` | `float` | `0.25` | Critic team win-probability BCE weight |
| `--vf-loss-type` | `str` | `"smooth_l1"` | `"smooth_l1"` \| `"mse"` |
| `--ent-coef` | `float` | `0.002` | Entropy bonus coefficient |
| `--kl-lr-target` | `float` | `0.015` | Soft approx-KL target for adaptive `lr_mult` |
| `--kl-early-stop` | `float` | `0.025` | Hard approx-KL early-stop per PPO epoch |
| `--max-grad-norm` | `float` | `0.5` | Gradient clipping norm |
| `--policy-temp` | `float` | `1.0` | On-policy sampling temperature |

#### Critic Architecture
| Flag | Type | Default | Notes |
|---|---|---|---|
| `--critic-dim` | `int` | `256` | `CentralizedTeamCritic` Transformer dim |
| `--critic-layers` | `int` | `2` | `CentralizedTeamCritic` layers |
| `--critic-heads` | `int` | `4` | `CentralizedTeamCritic` attention heads |
| `--critic-ffn` | `int` | `768` | `CentralizedTeamCritic` FFN dim |

#### Feature Switches Owned by C (ALL Default OFF)
| Flag | Type | Default | Notes |
|---|---|---|---|
| `--enable-wait` | flag | `False` | Enable combat `WAIT` action column (default OFF) |
| `--wait-logit-bias` | `float` | `-2.0` | Initial `student.wait_logit_bias` when `--enable-wait` is ON (fresh start) |
| `--aux-eps-prob` | `float` | `0.0` | Aux seat $\epsilon$-random error probability (default OFF) |
| `--aux-subopt-prob` | `float` | `0.0` | Aux seat suboptimal policy probability (default OFF) |
| `--aux-old-ckpt-prob` | `float` | `0.0` | Aux seat old-ckpt teammate probability (default OFF) |
| `--aux-eps-choices` | `str` | `"0.05,0.10,0.20"` | Comma-separated $\epsilon$ choices when `--aux-eps-prob > 0` |
| `--aux-subopt-temp` | `float` | `2.0` | High-temperature fallback for suboptimal aux seats |
| `--old-ckpt-pool-size` | `int` | `4` | Bounded disk-backed bf16 old-ckpt pool size |
| `--old-ckpt-snapshot-interval` | `int` | `10` | PPO updates between adding actor snapshots to old-ckpt pool |

#### System & Checkpointing
| Flag | Type | Default | Notes |
|---|---|---|---|
| `--device` | `str` | `"cuda"` | `"cuda"` on G4, `"cpu"` on Mac |
| `--bf16` | flag | `False` | Mixed-precision bf16 on CUDA |
| `--packed` / `--no-packed` | flag | `True` | Packed varlen forward for both Actor and Critic |
| `--milestone-urows` | `int` | `2_000_000` | Save EMA milestone every 2M PPO steps |
| `--save-every-sec` | `float` | `540.0` | Periodic `latest_resume_state.pt` save interval |
| `--log-every` | `int` | `1` | Print cadence |
| `--seed` | `int` | `20261209` | Master RNG seed |

### 2.3 Output Checkpoints & Log Contract (For B's Boot & Eval)
1. **EMA Milestones**:
   - Path: `<out_dir>/ckpts/mp_ppo_student_ema_{tag_m:.1f}M_bf16.pt` (e.g. `2.0M`, `4.0M`, `6.0M`, `8.0M`) and `mp_ppo_student_ema_final_bf16.pt`.
   - Format: **`mp_spire_student/1`** (written via `train_mp_mopd.save_mp_student_ema_ckpt`), directly loadable by `load_mp_student_from_ckpt(...)` and B's `eval_mp_zeroshot.py`.
   - `meta` contains `stage="M2_CTDE_PPO"`, `step`, `urows`, `milestone_m`, `enable_wait`, `kl_init_beta`, `actor_lr`, `clip_eps`, `init_ckpt`, `wall_s`.
2. **Resume State**:
   - Path: `<out_dir>/ckpts/latest_resume_state.pt` (atomic `.tmp` + `os.replace`).
   - Format: **`mp_m2_resume/1`** containing `student_state_dict`, `ema_state_dict`, `critic_state_dict`, `critic_config`, `actor_opt_state_dict`, `critic_opt_state_dict`, `phase` (`"v0"` | `"ppo"`), `warmup_step`, `warmup_urows`, `warmup_done`, `warmup_ev`, `step`, `opt_step`, `urows`, `next_milestone_idx`, `lr_mult`, `wall_s_accum`, `init_wait_logit_bias`, `old_ckpt_pool_state`, `pool_stats`.
3. **Signals & Exit**:
   - On `SIGTERM` / `SIGINT`, saves `latest_resume_state.pt` cleanly and exits `0`.
   - Never aborts on slow throughput (crash detector only: NaN/Inf, worker death, IPC timeout).
   - Writes `train_mp_m2.jsonl`, `v0_warmup_summary.json`, `throughput_check.json`, `train_mp_m2_summary.json`, and on crash `crash.json`.

---

## 3. A ↔ C Interface: WAIT, Per-Seat CycleBan, Aux AI & Old Ckpt Pool

A implements `mp_ppo_pool.py` and `train_mp_ppo.py` assuming all C switches default to **OFF**, while leaving clean parameter slots and protocol hooks so C's implementations plug in directly without breaking A.

### 3.1 `critic_private_screens()` Isolation (Already Implemented by A)
- In `mp_env_adapter.py`:
  - `MpDecisionObs.all_seats_private_options: list[CommPrivateOption]` = actor-visible teammate private screens (`use_rel_seat=True`, empty when `comm_enabled=False`).
  - `MpDecisionObs.critic_private_options: list[CommPrivateOption] | None` = `env.critic_private_screens()` converted with `use_rel_seat=False` (`abs_seat`), **ALWAYS populated regardless of `comm_enabled`**.
- **Request for C in `mp_rollout.py`**: when feeding `CentralizedTeamCritic` and populating `MpStepRecord.team_priv_opts`, read:
  ```python
  critic_priv_opts = (
      list(obs.critic_private_options)
      if obs.critic_private_options is not None
      else list(obs.all_seats_private_options)
  )
  ```
  while keeping `seat_extras.comm_options = list(obs.all_seats_private_options) if eff_comm_on else []`.

### 3.2 WAIT Action Switch & `wait_logit_bias`
- Expected helper signature (C may export in `mp_rollout.py` or `mp_env_pool.py`; A provides compatible local fallback):
  ```python
  def apply_wait_logit_bias(
      student: MultiSeatSpireStudent,
      wait_logit_bias: float = -2.0,
      *,
      only_if_zero: bool = True,
  ) -> None: ...
  ```
- Pool / Worker behavior when `enable_wait=True`:
  - `MpEnvConfig(enable_wait=True, ...)`
  - `skip_forced_single` MUST NOT auto-step frames where `obs.has_wait` is True (`n_total_legal >= 2`).
  - `SingleSeatExtras.wait_legal = bool(obs.has_wait)` for `n_seats > 1` (and `False` when `n_seats == 1` in a mixed batch with `force_wait_slot=True`).
  - Batched logits have shape `[B, a_pad + 1]`, with `WAIT` at column `a_pad`.
  - When `chosen_act == a_pad` (or `WAIT_ACTION = -1`), worker steps `envs[si].step(int(obs.wait_action_index))` and **MUST NOT** call `CycleBan.record(...)` (set `cb.observed = None`).
- When `enable_wait=False` (default):
  - `MpEnvConfig(enable_wait=False, ...)`, `SingleSeatExtras.wait_legal = None`, `force_wait_slot=False`, logits have shape `[B, a_pad]`.

### 3.3 Per-Seat `CycleBan`
- One `CycleBan(vocab, commit_select=False, mode="mask")` per seat `0..n_seats-1` inside each env slot, reset on every episode reset.
- Legal mask helper signature:
  ```python
  def build_mp_legal_mask(
      samples: Sequence[Sample],
      n_sh_list: Sequence[int],
      a_pad: int,
      *,
      wait_legal_list: Sequence[bool] | None = None,
      device: torch.device | str = "cpu",
      pin: bool = False,
  ) -> torch.Tensor:
      """Returns bool[B, a_pad] (or bool[B, a_pad + 1] if wait_legal_list is not None).
      Applies CycleBan slots from sample.history[-CYCLE_BAN_SLOTS:] ONLY to [0..n_sh-1];
      never masks the WAIT column (a_pad). Falls back to unbanned [0..n_sh-1] if all banned.
      """
  ```
- During PPO learner updates, the exact same CycleBan mask is applied to `actor_logits` before `log_softmax` / Reverse-KL so rollout behavior policy and learner policy share identical legal support!

### 3.4 Auxiliary AI Error Mixture ($\epsilon$-random / Suboptimal / Old Ckpt)
- Single source of truth: `MpEnvConfig.helper = HelperAiConfig(enabled=False)` ALWAYS inside `MultiplayerEnv` (prevents READINESS #7 ① double-perturbation).
- Uses `mp_env_adapter.AuxScheduleConfig` (default `CLEAN_AUX_CFG`: `p_current=1.0`, all others `0.0`).
- Per-episode role draw: `sample_episode_roles(n_seats, rng, aux_cfg, n_old_ckpts=len(old_ckpt_pool))`.
- Per-step action selection: `select_action_with_aux(cur_logits, role, rng, aux_cfg=aux_cfg, old_logits=old_logits, policy_temp=policy_temp) -> (action_col, logp_under_current, is_replaced)`.
- **PPO masking invariant**:
  - `pol_mask = (~is_replaced) & (n_legal > 1)` -> `is_replaced=True` steps have **strictly 0.0 gradient** on Actor (PG + KL + entropy).
  - `val_mask = True` (all valid steps) -> `is_replaced=True` steps **STAY** in per-seat GAE value chain and Critic loss (`vf_loss` + `win_bce_loss`).

### 3.5 Disk-Backed BF16 Old Checkpoint Pool (`OldCkptPoolProtocol`)
If C implements a disk-backed bf16 old-checkpoint pool (e.g. `OldCkptPool` in `mp_env_pool.py` or `mp_old_ckpt_pool.py`), A integrates with any object matching this protocol:
```python
class OldCkptPoolProtocol(Protocol):
    def __len__(self) -> int: ...

    def add_snapshot(
        self,
        student: MultiSeatSpireStudent,
        *,
        step: int = 0,
        urows: int = 0,
    ) -> Path | None:
        """Save compact bf16 snapshot to disk (bounded FIFO of `max_size`) and keep eval handle."""
        ...

    @torch.inference_mode()
    def infer_logits(
        self,
        pool_idx: int,
        seat_batch: Mapping[str, torch.Tensor],
        mp_extras: MultiSeatExtras,
        *,
        bf16: bool = False,
        use_packed: bool = True,
    ) -> torch.Tensor:
        """Return fp32 logits [B_sub, A_tot] from snapshot `pool_idx`."""
        ...

    def state_dict(self) -> dict[str, Any]:
        """Serializable metadata (ordered snapshot file paths + max_size) for resume."""
        ...

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        student_template: MultiSeatSpireStudent,
        device: torch.device | str = "cpu",
    ) -> None:
        """Reload bf16 snapshots from disk on resume."""
        ...
```
- When `--aux-old-ckpt-prob == 0.0` (default), no snapshots are created or loaded (0 VRAM, 0 disk I/O).
- When `--aux-old-ckpt-prob > 0.0`, `train_mp_ppo.py` and `mp_ppo_pool.py` directly use C's `OldCkptPool` (`mp_rollout.OldCkptPool`, including `infer_batch_grouped` + post-CycleBan mask) as the single source of truth.

### 3.6 Implemented by C (`mp_rollout.py`, `mp_env_pool.py`, `mp_env.py`)

All Part C switches default to **OFF** so M1 default rollout behavior is bit-for-bit unchanged.

#### Exported Symbols (defined in `mp_rollout.py` and re-exported in `mp_env_pool.py`)
```python
DEFAULT_M2_AUX_CFG: AuxScheduleConfig  # 40% current / 30% eps_random / 15% suboptimal / 15% old_ckpt; eps=(0.05, 0.10, 0.20)

def is_clean_aux_cfg(cfg: AuxScheduleConfig) -> bool: ...

def make_aux_schedule_config(
    *,
    enabled: bool = False,
    p_current: float = 0.40,
    p_eps_random: float = 0.30,
    p_suboptimal: float = 0.15,
    p_old_ckpt: float = 0.15,
    eps_choices: Sequence[float] = (0.05, 0.10, 0.20),
    suboptimal_temp: float = 2.0,
    suboptimal_rank23_prob: float = 0.50,
) -> AuxScheduleConfig: ...

def assert_no_double_helper(env: Any, aux_cfg: AuxScheduleConfig) -> None: ...

def apply_wait_logit_bias(
    student: MultiSeatSpireStudent,
    wait_logit_bias: float = -2.0,
    *,
    only_if_zero: bool = True,
) -> bool: ...

def build_mp_legal_mask(
    samples: Sequence[Sample],
    n_sh_list: Sequence[int],
    a_pad: int,
    *,
    wait_legal_list: Sequence[bool] | None = None,
    device: torch.device | str = "cpu",
    pin: bool = False,
) -> Tensor: ...

class OldCkptPool:  # satisfies OldCkptPoolProtocol
    FORMAT = "mp_old_ckpt_bf16/1"
    def __init__(
        self,
        pool_dir: Path | str | None = None,
        *,
        max_size: int = 4,
        device: torch.device | str = "cpu",
        bf16_mem: bool = True,
        keep_on_device: bool = True,
    ) -> None: ...
    def __len__(self) -> int: ...
    def add_snapshot(self, student: MultiSeatSpireStudent, *, step: int = 0, urows: int = 0) -> Path | None: ...
    def infer_logits(
        self,
        pool_idx: int,
        seat_batch: Mapping[str, Tensor],
        mp_extras: MultiSeatExtras,
        *,
        bf16: bool = True,
        use_packed: bool = True,
    ) -> Tensor: ...
    def infer_batch_grouped(
        self,
        samples: Sequence[Sample],
        extras_list: Sequence[SingleSeatExtras],
        row_pool_pairs: Sequence[tuple[int, int]],
        tokenizer: Tokenizer,
        *,
        force_wait_slot: bool = False,
        bf16: bool = True,
        use_packed: bool = True,
    ) -> dict[int, np.ndarray]: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        student_template: MultiSeatSpireStudent,
        device: torch.device | str = "cpu",
    ) -> None: ...
    def memory_summary(self) -> dict[str, Any]: ...
```

#### Config & Rollout Signature Additions
- `mp_env.py`: `HelperAiConfig.enabled` now defaults to `False` (rollout-layer `AuxScheduleConfig` + `select_action_with_aux` is the single source of truth).
- `mp_rollout.collect_mp_rollouts`: `aux_cfg: AuxScheduleConfig = CLEAN_AUX_CFG`, `enable_wait: bool = False`, `wait_logit_bias: float | None = -2.0`, `old_ckpts: OldCkptPool | Sequence[MultiSeatSpireStudent] = ()`; feeds `obs.critic_private_options` to `CentralizedTeamCritic` and `MpStepRecord.team_priv_opts` per §3.1; guards `cb.record` when `is_wait_chosen` or `chosen_act in cb.active_bans`.
- `mp_env_pool.MpPoolConfig`: added `wait_logit_bias: float = -2.0`, `aux_cfg: AuxScheduleConfig = CLEAN_AUX_CFG` (`enable_wait: bool = False` preserved).
- `mp_env_pool.MpEnvPool.step_round` / `collect_items`: `teacher_bank: BatchedMpTeacherBank | None = None`, added `old_ckpt_pool: OldCkptPool | Sequence[MultiSeatSpireStudent] | None = None`.
- `mp_env_pool.MpTrainItem`: added optional trailing fields `seat: int = 0`, `action: int = -1`, `logp_old: float = 0.0`, `aux_type: str = AUX_CURRENT`, `is_wait_action: bool = False`.

---

## 4. A's Core Math & Loss Signatures (`mp_ppo.py`)

```python
@dataclass
class MpPPOConfig:
    actor_lr: float = 1e-5
    critic_lr: float = 1e-4
    clip_eps: float = 0.1
    kl_init_beta: float = 0.2        # Reverse-KL anchor to frozen initial policy pi_0
    gamma: float = 0.9998
    gae_lam: float = 0.95
    vf_coef: float = 0.5
    win_bce_coef: float = 0.25
    vf_loss_type: str = "smooth_l1"  # "smooth_l1" | "mse"
    ent_coef: float = 0.002
    target_kl: float = 0.025
    kl_lr_target: float = 0.015
    max_grad_norm: float = 0.5
    ...

def compute_mp_critic_losses(
    critic_value: Tensor,
    critic_pwin_logit: Tensor,
    *,
    returns: Tensor,
    values_old: Tensor,
    win_target: Tensor,
    win_mask: Tensor,
    val_mask: Tensor,
    vf_coef: float = 0.5,
    win_bce_coef: float = 0.25,
    vf_loss_type: str = "smooth_l1",
    value_clip: float | None = None,
) -> tuple[Tensor, Tensor, Tensor, int]: ...

def compute_mp_ppo_losses(
    actor_logits: Tensor,
    critic_value: Tensor,
    critic_pwin_logit: Tensor,
    *,
    actions: Tensor,
    logp_old: Tensor,
    advantages: Tensor,
    returns: Tensor,
    values_old: Tensor,
    win_target: Tensor,
    win_mask: Tensor,
    pol_mask: Tensor,
    val_mask: Tensor,
    n_replaced: int,
    cfg: MpPPOConfig,
    ref_probs: Tensor | None = None,
    ref_logits: Tensor | None = None,
) -> MpPPOLossOut: ...
```
