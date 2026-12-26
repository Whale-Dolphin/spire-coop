# Testing & Verification Guide (`docs/TESTING.md`)

`spire-coop` separates fast, deterministic CPU tests from optional tests that require a locally built C# `SpireHost` binary, locally extracted `catalog.json` / `vocab.json`, or trained model checkpoints.

---

## 1. Stage × Layer Test Matrix

| Stage | Contract Verified | Fixture / Data | Key Assertions | Command | Frequency | Status |
|---|---|---|---|---|---|---|
| **Repo Hygiene & Security** | Zero weights, game binaries, `catalog.json`, >5 MiB files, personal paths, or secrets | Entire working tree (`git ls-files`) | 0 hygiene/secret violations | `pytest tests/test_repo_hygiene.py -v` | Every PR / pre-commit | **Implemented & Passing (1/1)** |
| **Inference Policy API (`CoopPolicy`)** | Ego-frame rotation, `comm_on/off`, `WAIT` legality & deadlock guard, `wait_logit_bias_override`, solo compat, `model.training` restoration | Synthetic `Vocab` + `FakeHost` 2-seat combat frames + tiny models | Exact prob shapes/sums, WAIT blocked when `wait_legal=False`, host action indices valid | `pytest tests/inference/test_policy_api.py -v` | Every PR | **Implemented & Passing (2/2)** |
| **Solo Distillation Loss (`MOPD`)** | JSD exactness, many-to-one action-group invariance, autograd finite-diff, schedule & exclusion | Synthetic tensors | Exact analytical & finite-diff gradients, zero loss on excluded groups | `pytest tests/solo/test_mopd_loss.py -v` | Every PR | **Implemented & Passing (5/5)** |
| **Solo PPO & SpireNet v2.0 Recipe** | Reward shaping fade, `reward_gamma`/`gae_gamma` split, `macro_micro` GAE + segment stitching, HL-Gauss 51-bin, `top_k_split`, exploration-by-kind, KL-subspace entropy, unbiased IPW subsampling, `seed_replay` + eval-panel isolation, G4 boot safety | Synthetic `FakeHost` frames, tiny `SpireToE2EStudent`, frozen panels | Finite grads, 0.0 policy leakage in `top_k_split`, EMA `strict=True` compat, exact IS ratio 1.0, 0 eval-seed leakage | `pytest tests/solo/test_stage_c_ppo.py tests/solo/test_solo_spirenet_recipe.py -v` | Every PR | **Implemented & Passing (21/21)** |
| **Multiplayer Environment (`MultiplayerEnv`)** | 1–4 seat union splitting, ego rotation, `WAIT` + deadlock guard, H5-2 order, `MEND` AUX rotation, `comm` leak isolation, helper AI & `pg_mask`, `ABORTED` vs `STEP_CAP`, Critic private screen isolation | Synthetic `FakeHost` frames + frozen s1–s4 panels | Zero private-screen leakage under `comm_off`, exact deadlock prevention, exact terminal classification | `pytest tests/multiplayer/test_mp_env.py tests/multiplayer/test_reservoir_sampling.py -v` | Every PR | **Implemented & Passing (26/26)** |
| **Multiplayer Models, M1 & M2 Readiness** | 1-seat bit-exactness (incl. 70M scale), CTDE isolation, M1 masking (MEND + 43 MP-only cards), dense vs packed parity, M2 `macro_micro` GAE + `seat_trace_decay`, HL-Gauss 51-bin Critic, unbiased IPW, `seed_replay`, FCP/helper mix, `mp_m2_boot.py --dry-run` CLI + `bash -n` | `vocab.json` + `catalog.json` (via `SPIRE_ROOT` / `SPIRE_VOCAB` / `SPIRE_CATALOG`) + synthetic frames | `max_abs_diff == 0.0` on 1-seat equivalence, 0.0 grad on masked MP actions, exact packed/dense parity, 0 unknown CLI flags | `pytest tests/multiplayer/test_mp_train.py tests/multiplayer/test_mp_m1_readiness.py tests/multiplayer/test_mp_m2_part_c.py tests/multiplayer/test_mp_m2_readiness.py -m "not real_host and not real_weights" -v` | Every PR (with local vocab) | **Implemented & Passing (39/39)** |
| **Real SpireHost + Real Weights E2E Smoke (Solo & 2-Seat MP)** | Full production load via `CoopPolicy.from_checkpoint`, real C# `SpireHost` process, `MultiplayerEnv`, `CycleBan`, `comm_enabled=True`, `enable_wait=True` | Local `SpireHost` (`SPIRE_HOST_CMD`), local `vocab.json`/`catalog.json`, local solo & MP `.pt` checkpoints (`SPIRE_SOLO_CKPT`, `SPIRE_MP_CKPT`) | `strict=True` checkpoint load, >= 5 solo decisions and >= 6 2-seat decisions, finite normalized action probabilities, clean host shutdown | `pytest tests/e2e/test_real_host_smoke.py -v` | Release / local verification | **Implemented & Passing (2/2)** |

---

## 2. Running Tests

### Fast Unit & Readiness Suite (Default)

```bash
OMP_NUM_THREADS=1 WANDB_MODE=disabled \
SPIRE_ROOT=/path/to/spirenet \
pytest -m "not real_host and not real_weights and not cuda" -v
```

- Tests that only use synthetic vocabularies (`test_repo_hygiene.py`, `test_policy_api.py`, `test_mopd_loss.py`, `test_stage_c_ppo.py`, `test_reservoir_sampling.py`) run even without `SPIRE_ROOT` or `catalog.json`.
- Tests requiring `vocab.json` / `catalog.json` skip cleanly if `SPIRE_VOCAB` / `SPIRE_CATALOG` (or `SPIRE_ROOT`) are not set.

### Optional Real SpireHost & Real Weights E2E Smoke Tests

Provide your locally built SpireHost launcher and locally trained/obtained checkpoints via environment variables (never place checkpoints inside this repository):

```bash
OMP_NUM_THREADS=1 DOTNET_PROCESSOR_COUNT=1 WANDB_MODE=disabled \
SPIRE_ROOT=/path/to/spirenet \
SPIRE_HOST_CMD=/path/to/run_spirehost.sh \
SPIRE_VOCAB=/path/to/spirenet/host/vocab/vocab.json \
SPIRE_CATALOG=/path/to/spirenet/host/vocab/catalog.json \
SPIRE_SOLO_CKPT=/path/to/solo_student_ema.pt \
SPIRE_MP_CKPT=/path/to/mp_student_ema.pt \
pytest tests/e2e/test_real_host_smoke.py -v
```

### Pytest Markers

Defined in `pyproject.toml`:
- `real_host`: spawns a real C# `SpireHost` binary (`SPIRE_HOST_CMD`).
- `real_weights`: loads real `.pt` checkpoints (`SPIRE_SOLO_CKPT`, `SPIRE_MP_CKPT`).
- `cuda`: requires an NVIDIA CUDA GPU.

## Parallel four-seat Global B2 evaluation

Use a frozen panel and a fresh output directory for each attempt. Each spawned
process owns a policy replica on the selected device and up to `--batch-size`
game hosts. Start with two processes and check memory and CPU headroom before
increasing concurrency. Set the usual vocabulary and host environment variables.

```bash
OMP_NUM_THREADS=1 DOTNET_PROCESSOR_COUNT=1 python scripts/eval_global.py \
  --ckpt "$MODEL" --seats 4 --games 1000 --seed-file "$PANEL" \
  --device cuda --packed --processes 2 --batch-size 16 --refill \
  --out-dir runs/eval-a
```

Processes take alternating panel indices. With `--refill` a freed slot starts
the next game immediately while longer games keep their own host and menu state.
The default single-process mode without refill keeps fixed batches.

Parallel runs flush completed games to `lane-*.jsonl`. To recover after an
interruption, repeat the command with `--resume-from runs/eval-a` and a new
`--out-dir runs/eval-b`. The evaluator checks the model digest, panel, seat count,
device, packed mode and host command. Keep the engine and vocab files unchanged.
It reuses wins and losses, ignores a truncated final line and rejects duplicates.
The final games file follows panel order. Compare `new_valid_per_minute` in the
summary across fresh runs, including startup and the final games. For paired
win rates use the same valid seeds and lineups across models. A 1,000-game
request can yield fewer valid pairs if a host fails. Batch composition can
affect floating-point ties, so keep the schedule consistent across arms.

For hosts with slow individual steps, try `--host-threads 2 --refill` to
advance separate game hosts concurrently within each process. The default
is one thread. Threads share the inference process and keep the original
slot order when forming a batch. Benchmark this separately from process
count. Limit the product of processes and batch size to the number of
simulators your machine can run without excessive scheduler wait.

Use `--bf16` on supported devices to opt into bfloat16 autocast. Keep precision
fixed across checkpoints. Recovery refuses to mix FP32 and BF16 results.

With `--pipeline`, each process alternates between two groups of up to
`--batch-size` hosts and automatically enables refill. While one group runs
policy inference the host thread pool advances the other. Budget for up to
`2 * processes * batch_size` simulators. To compare at fixed host count,
halve the batch size when switching from refill to pipeline mode.

## Multiplayer PPO throughput

Run `pytest -q tests/multiplayer/test_ppo_pipeline.py` with the real SpireHost
fixtures enabled to exercise two consecutive rollouts with four and six simulators.
Check the real-host test ran before interpreting a green result.

For a single 96 GB G4, the following candidate flags can be appended to a
multiplayer global PPO training command after the controlled experiment ends.

```text
--workers 16 --envs-per-worker 16 --rollout-groups 2 --prefetch 3
--minibatch-size 4096 --microbatch-size 256 --critic-eval-batch 384
--gpu-monitor-interval-s 1
```

Compare matched PPO updates after warmup at fixed rollout steps, optimizer
minibatch, precision and sampling settings. Changing the host count can change
the trajectories. Check retained rows per second (`kept_rows_per_s`), drift
and evaluation quality together. This rate excludes between-update saves.
Track `actor_collate_s` and `group_wait_s` to locate CPU stalls. The latter
only counts exposed waits in the double-buffered loop.

On CUDA, `phase_gpu` reports device-wide rollout and learner samples. Weight
mean watts and utilization by sample count across both phases. Zero samples
means no measurement. Monitoring is disabled by default.

To test startup independently, add `--pair-host-starts` with subprocess
workers. This launches two hosts before resetting them in the original slot
order. Keep the worker count and environments per worker fixed. Compare the
time from process launch to the first update and retained rows per second
across a full checkpoint interval, including startup and saves.
