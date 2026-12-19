# spire-coop Architecture & Migration Plan

## 1. Diagnosis of the Legacy Research Directory (`mopd_sh/`)

Before organizing `spire-coop`, we audited the original research directory (`mopd_sh/`, 222 non-output files across 6 nested folders):

- **Mixed concerns & flat `sys.path.insert` wiring**: 32 production modules lived across `feature_redesign/`, `g4_opt/`, `rl_finetune/`, `multiplayer/`, and `multiplayer/train/`, relying on brittle `sys.path.insert(0, ...)` blocks and hardcoded local home-directory paths.
- **Hidden external coupling**: `spire_e2e_student.py`, `packed_student.py`, `mp_packed_student.py`, and `student_rl_wrapper.py` imported 5 small PyTorch classes (`Block`, `PolicyHead`, `ValueModule`, `Varlen`, `NetConfig`) from an unrelated monorepo (`ppo.e2e.net`), forcing every training/eval environment to carry `ppo_py/` solely for ~220 lines of standard Transformer primitives.
- **Co-mingled deprecated experiments & one-off audits**: Rejected Stage D fork GRPO / multi-world relabeling / loss probe (~14k lines), legacy `sts2-rs` converter scripts, and one-off diagnostics lived side-by-side with the production solo/multiplayer stack.

## 2. Target Package Architecture (`src/spire_coop/`)

`spire-coop` follows strict separation of concerns, responsibility-named modules (no catch-all `utils.py`), and a strictly downward dependency DAG:

```text
config.py
   │
   ▼
models/         (backbone, clean_mech, solo_student, mp_coop_catalog, mp_student, packed, mp_packed)
   │
   ▼
runtime/        (frame_utils, fast_worker_ipc, fast_teacher_runner, shared_teacher_graph)
   │
   ├──► solo/distill/        (loss, trainer)
   ├──► solo/rl/             (ppo_math, rollout_buffer, worker_pool, student_wrapper, trainer)
   ├──► multiplayer/env/     (mp_env, env_adapter)
   │        │
   │        ├──► multiplayer/distill/   (loss, rollout, env_pool, trainer)
   │        └──► multiplayer/rl/        (ppo, ppo_pool, trainer)
   │
   ├──► evaluation/          (solo_eval, solo_rl_gate, mp_batched, mp_zeroshot, mp_gate, mcnemar)
   └──► inference/           (policy: CoopPolicy, PolicyConfig, PolicyDecision)
           ▲
           │
   scripts/ & infra/g4/      (thin CLI wrappers & parameterized remote GPU launchers)
```

### Key Design Decisions

1. **Zero `ppo.e2e` external dependency**: Extracted the 5 MIT-licensed PyTorch primitives into `src/spire_coop/models/backbone.py` with full attribution in `NOTICE`, preserving exact checkpoint `state_dict` key parity (`strict=True`).
2. **External SpireNet (`spire.*`) dependency**: SpireNet (`https://github.com/YuuLuo/spirenet`, MIT, tested at commit `192d5c6`) is consumed via editable install (`pip install -e /path/to/spirenet/py`), avoiding duplicated SpireHost C# builds or accidental game-asset leakage into `spire-coop`.
3. **Production-only scope**: Deprecated experiments (Stage D Fork GRPO, multi-world relabeling, loss probe, Plan B holdout, legacy `sts2-rs` converter scripts) and one-off audits are excluded from code; key takeaways are preserved concisely in `docs/recipes/solo_spirenet_ppo.md` and `docs/reports/`.
4. **Mod-ready inference boundary**: `spire_coop.inference.policy` isolates model loading, ego-frame canonicalization, `CycleBan`, `comm` toggle, and `WAIT` handling behind a stable typed API (`CoopPolicy`).

## 3. Naming Rules

- Concrete domain names: `backbone.py`, `clean_mech.py`, `ppo_math.py`, `rollout_buffer.py`, `env_adapter.py`, `policy.py` ✓
- Avoid catch-all buckets: `utils.py`, `helpers.py`, `common.py`, `misc.py` ✗
- Declarative configs and frozen seed panels live outside source code under `configs/`.
- Tests mirror `src/spire_coop/` under `tests/{models,solo,multiplayer,inference,e2e}/`.

## 4. Source → Target Module Map

| Legacy Path (`mopd_sh/`) | New Path (`spire-coop/`) | Responsibility |
|---|---|---|
| *(adapted from `spire-mentor` `ppo/e2e/net.py`)* | `src/spire_coop/models/backbone.py` | Self-contained SwiGLU Transformer, `Varlen`, `PolicyHead`, `ValueModule` |
| `feature_redesign/clean_mech.py` | `src/spire_coop/models/clean_mech.py` | General-purpose mechanic encoder |
| `feature_redesign/spire_e2e_student.py` | `src/spire_coop/models/solo_student.py` | 70.6M unified solo student + native tokenizer adapter |
| `multiplayer/mp_coop_catalog.py` | `src/spire_coop/models/mp_coop_catalog.py` | Cooperative card/potion/event/relic catalog metadata |
| `multiplayer/train/mp_student.py` | `src/spire_coop/models/mp_student.py` | 72.5M `MultiSeatSpireStudent` & `CentralizedTeamCritic` |
| `g4_opt/packed_student.py` | `src/spire_coop/models/packed.py` | Varlen packed-batch solo forward & EMA utilities |
| `multiplayer/train/mp_packed_student.py` | `src/spire_coop/models/mp_packed.py` | Varlen packed-batch multi-seat actor & critic |
| `feature_redesign/frame_utils.py` | `src/spire_coop/runtime/frame_utils.py` | Frame trailer stripping & legal action helpers |
| `g4_opt/fast_worker_ipc.py` | `src/spire_coop/runtime/fast_worker_ipc.py` | Low-overhead worker IPC serialization |
| `g4_opt/fast_teacher_runner.py` | `src/spire_coop/runtime/fast_teacher_runner.py` | Batched SpireNet teacher inference |
| `feature_redesign/shared_pool_teacher_graph.py` + `mp_teacher_buckets` | `src/spire_coop/runtime/shared_teacher_graph.py` | Shared-pool CUDA graph teacher inference & 1–4 seat buckets |
| `mopd_loss.py` | `src/spire_coop/solo/distill/loss.py` | Solo MOPD JSD/KL/value losses |
| `feature_redesign/train_spire_e2e_mopd.py` | `src/spire_coop/solo/distill/trainer.py` | Solo online MOPD distillation trainer |
| `rl_finetune/ppo_math.py` | `src/spire_coop/solo/rl/ppo_math.py` | Solo PPO losses, Reverse-KL, subspace entropy, IPW subsampling |
| `rl_finetune/ppo_rollout_buffer.py` | `src/spire_coop/solo/rl/rollout_buffer.py` | `macro_micro` GAE & cross-segment stitching buffer |
| `rl_finetune/ppo_worker_pool.py` | `src/spire_coop/solo/rl/worker_pool.py` | Multi-process solo PPO rollout pool & `seed_replay` |
| `rl_finetune/student_rl_wrapper.py` | `src/spire_coop/solo/rl/student_wrapper.py` | HL-Gauss 51-bin, `top_k_split` critic & aux heads |
| `rl_finetune/train_stage_c_ppo.py` | `src/spire_coop/solo/rl/trainer.py` | Solo PPO trainer (SpireNet v2.0 recipe) |
| `multiplayer/mp_env.py` | `src/spire_coop/multiplayer/env/mp_env.py` | 1–4 seat cooperative AEC wrapper over SpireHost |
| `multiplayer/train/mp_env_adapter.py` | `src/spire_coop/multiplayer/env/env_adapter.py` | Ego rotation, MP mask, incremental team reward tracker |
| `multiplayer/train/mp_m1_loss.py` | `src/spire_coop/multiplayer/distill/loss.py` | Masked multi-seat M1 distillation loss |
| `multiplayer/train/mp_rollout.py` | `src/spire_coop/multiplayer/distill/rollout.py` | Multi-seat rollout & trajectory packing |
| `multiplayer/train/mp_env_pool.py` | `src/spire_coop/multiplayer/distill/env_pool.py` | Multi-process M1 rollout pool |
| `multiplayer/train/train_mp_mopd.py` | `src/spire_coop/multiplayer/distill/trainer.py` | M1 multi-seat distillation trainer |
| `multiplayer/train/mp_ppo.py` | `src/spire_coop/multiplayer/rl/ppo.py` | M2 CTDE PPO math (`macro_micro` GAE, HL-Gauss, subspace KL, IPW) |
| `multiplayer/train/mp_ppo_pool.py` | `src/spire_coop/multiplayer/rl/ppo_pool.py` | M2 rollout pool, helper AI mix, WAIT calibration, `seed_replay` |
| `multiplayer/train/train_mp_ppo.py` | `src/spire_coop/multiplayer/rl/trainer.py` | M2 CTDE PPO trainer (SpireNet v2.0 recipe) |
| `feature_redesign/eval_spire_e2e_mopd.py` | `src/spire_coop/evaluation/solo_eval.py` | Solo SpireHost evaluator |
| `rl_finetune/eval_rl_gate.py` | `src/spire_coop/evaluation/solo_rl_gate.py` | Solo RL regression/midpoint gate + seed safety |
| `multiplayer/eval_mp_batched.py` | `src/spire_coop/evaluation/mp_batched.py` | Batched single-GPU 1–4 seat evaluator |
| `multiplayer/eval_mp_zeroshot.py` | `src/spire_coop/evaluation/mp_zeroshot.py` | Zero-shot & teacher-vs-student multiplayer evaluator |
| `multiplayer/eval_mp_m2_gate.py` | `src/spire_coop/evaluation/mp_gate.py` | M2 milestone paired gate evaluator |
| `multiplayer/compare_mp_mcnemar.py` | `src/spire_coop/evaluation/mcnemar.py` | Paired McNemar significance test |
| *(new)* | `src/spire_coop/inference/policy.py` | Mod-ready `CoopPolicy` inference API |
