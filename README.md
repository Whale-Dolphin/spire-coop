# spire-coop

**Multiplayer Cooperative AI for *Slay the Spire 2* (with Solo Base)**

[简体中文](README.zh-CN.md)

`spire-coop` is a PyTorch training, evaluation, and inference codebase for **1–4 seat cooperative *Slay the Spire 2* agents** built on top of a unified 6-character solo base model. It implements:

- **Unified Solo Base (`SpireToE2EStudent`, 70.6M params)**: native SpireHost tokenization + 6-layer SwiGLU Transformer covering all 6 characters (`IRONCLAD`, `SILENT`, `DEFECT`, `REGENT`, `NECROBINDER`, `FOOL`), distilled via online MOPD and fine-tuned with a SpireNet v2.0-grade solo PPO recipe.
- **Multiplayer Cooperative Model (`MultiSeatSpireStudent`, 72.5M params + `CentralizedTeamCritic`)**: ego-frame relative-seat embeddings, seat-count FiLM conditioning, cooperative action/card/potion/vote features, optional teammate communication channel (`comm_on` / `comm_off`), and a learned combat `WAIT` action with deadlock prevention.
- **M1 Multi-Seat Distillation & M2 CTDE PPO**: high-throughput batched worker pools, `macro_micro` GAE with `seat_trace_decay`, 51-bin HL-Gauss distributional critic, decision-kind exploration, Horvitz-Thompson unbiased confident subsampling, hard-case `seed_replay`, and partner-diversity training (`impatient`, noisy/biased, and historical checkpoints).
- **Unified Single-Player + Multiplayer In-Game Mod (`mod/SpireCoop/`, v0.1.0)**: single-player advisor/coach/autoplay + 2–4 player AI teammates + unified native HUD (`AI only` / `AI + me` / `Global` views) + **4-player Steam P2P live advice sync** via BaseLib (only the host runs the Python inference server; subscribed friends see live team probabilities with zero Python, zero GPU, and zero local weights).
- **Mod-Ready Inference API & Local Co-op Server (`spire_coop.inference.CoopPolicy` + `spire_coop.mod_bridge`)**: serves both **M1/M2 (`mp_spire_student/1`)** and **Global B2 (`team_global_b2/1`)** team checkpoints over loopback TCP (`127.0.0.1:19042`), with `--device auto` (probed CUDA `bf16`/`fp16` on Windows/Linux, automatic `fp32` CPU fallback on macOS/CPU hosts), Global B2 native combat `WAIT`, and **human-lead co-op assist** (AI partners wait for human players to vote first, follow human map/shared-event votes, and avoid claiming treasure relics already picked by teammates).

> **Disclaimer**: *Slay the Spire 2* is copyright Mega Crit Games. This project is independent and **not affiliated with or endorsed by Mega Crit Games**. This repository contains **no game assets, no game binaries/DLLs, no `catalog.json`, and no trained model weights** (neither SpireNet teacher weights nor `spire-coop` student weights).
>
> **Mod Compatibility Note**: `SpireCoop` is a unified single-player + multiplayer mod derived from `Spire Mentor`. **Do not enable `SpireCoop` and upstream `Spire Mentor` at the same time** in the game's mod list.

---

## Open-Source Projects Used & Attribution

`spire-coop` / `SpireCoop` stands on the shoulders of the *Slay the Spire 2* open-source ecosystem. Full license texts and file-level notices are in [`NOTICE`](NOTICE) and [`mod/SpireCoop/LICENSE.SpireMentor`](mod/SpireCoop/LICENSE.SpireMentor).

| Project | Author & License | How It Is Used in `spire-coop` / `SpireCoop` | Bundled? |
|---|---|---|---|
| **[Spire Mentor](https://github.com/tfriedel/spire-mentor)** | Thomas Friedel (MIT) | Base of the unified `mod/SpireCoop/` C# mod (single-player HUD/coach/autoplay, virtual partner network transport, lobby UI, localization, BaseLib settings) and Transformer backbone primitives (`src/spire_coop/models/backbone.py`). Extended with unified multiplayer views, M1/Global B2 inference, human-lead assist, and 4-player Steam P2P sync. | Adapted MIT source (license retained) |
| **[SpireNet & SpireHost](https://github.com/YuuLuo/spirenet)** | YuuLuo (MIT, commit `192d5c6`) | Headless C# `SpireHost` simulator & Python `spire.*` package (protocol, tokenizer, vocab, rewards, GAE, temperature, hard-case replay) for training/eval/inference; compile-time linked `SpireHost.Obs` observation encoder in `SpireCoop.csproj` (`-p:SPIREHOST_DIR=...`). | External dep (not copied) |
| **[BaseLib-StS2](https://github.com/Alchyr/BaseLib-StS2)** | Alchyr (Steam Workshop `3737335127`) | Required external runtime dependency (`>= 3.4.7`) for the in-game settings page (`ModConfig`) and 4-player Steam P2P custom networking (`ICustomMessage` / `CustomMessageWrapper`). | External dep (never bundled) |
| **[0Harmony / Lib.Harmony](https://github.com/pardeike/Harmony)** | Andreas Pardeike (MIT) | Runtime patching in `SpireCoop.dll` (HUD integration, virtual partner transport, prompt/room observation, shop/rest sync). | Game-provided (never bundled) |
| **[PyTorch](https://pytorch.org/) & [NumPy](https://numpy.org/)** | PyTorch / NumPy Contributors (BSD-3) | Local host training, evaluation, and neural-network inference backend (`spire-coop-mod-server`). | External Python env |

---

## Repository Structure

```text
spire-coop/
├── src/spire_coop/
│   ├── config.py                # Env-var & CLI path resolution (zero hardcoded personal paths)
│   ├── models/                  # Backbone primitives, CleanGeneralMech, Solo & MultiSeat students, packed varlen paths
│   ├── runtime/                 # Frame utilities, fast worker IPC, teacher runners & shared-pool CUDA graph
│   ├── solo/
│   │   ├── distill/             # MOPD loss & online solo distillation trainer
│   │   └── rl/                  # Solo PPO (SpireNet v2.0 recipe: HL-Gauss, macro_micro GAE, top_k_split, seed_replay)
│   ├── multiplayer/
│   │   ├── env/                 # 1-4 seat cooperative AEC env (`mp_env.py`) & ego-frame adapter (`env_adapter.py`)
│   │   ├── distill/             # M1 multi-seat distillation loss, rollout, worker pool & trainer
│   │   └── rl/                  # M2 CTDE PPO math, worker pool & trainer (SpireNet v2.0 recipe)
│   ├── evaluation/              # Solo eval/gate, batched & zero-shot MP evaluators, M2 gate, paired McNemar
│   ├── inference/               # Mod-ready `CoopPolicy` API (`Frame` / `SeatObservation` -> `PolicyDecision`)
│   └── mod_bridge/              # Local loopback inference server for the game mod (`spire-coop-mod-server`, protocol v1)
├── configs/                     # Example env file, recipe JSONs, Workshop VDF template, and frozen seed-only eval panels
├── scripts/                     # Thin CLI entrypoints, Workshop/Windows packaging scripts + `check_repo_hygiene.py`
├── mod/SpireCoop/               # Unified Single+Multiplayer C# mod (`SpireCoop` 0.1.0, HUD + AI partners + BaseLib 4-player P2P sync)
├── infra/g4/                    # Remote Linux GPU / Colab G4 orchestration (reference only; see infra/g4/README.md)
├── docs/                        # Architecture, Workshop release playbook, P2P advice sync design, recipes, audits & security review
└── tests/                       # Unit, readiness, policy API, hygiene & optional real-host E2E smoke tests
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the complete module map and dependency boundaries.

---

## Setup (Bring Your Own Legal Copy of *Slay the Spire 2*)

1. **Clone and build SpireNet + SpireHost** (tested commit `192d5c6`):
   - Follow [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) using your own legally owned copy of *Slay the Spire 2* to build `SpireHost.dll` and extract `host/vocab/vocab.json` and `host/vocab/catalog.json`.
2. **Create a Python 3.11+ environment** with PyTorch >= 2.7 and NumPy >= 2.0:
   ```bash
   pip install -e /path/to/spirenet/py
   pip install -e ".[dev]"
   ```
3. **Configure environment paths** (copy `configs/paths.example.env` to `.env`, which is git-ignored):
   ```bash
   export SPIRE_ROOT=/path/to/spirenet
   export SPIRE_HOST_CMD=/path/to/run_spirehost.sh
   export SPIRE_VOCAB=/path/to/spirenet/host/vocab/vocab.json
   export SPIRE_CATALOG=/path/to/spirenet/host/vocab/catalog.json
   export SPIRE_TEACHER_DIR=/path/to/local_teacher_checkpoints
   export OMP_NUM_THREADS=1
   export WANDB_MODE=disabled
   ```

---

## Training & Evaluation

All entrypoints can be run via `python -m spire_coop.<module>` or the thin wrappers in `scripts/`:

```bash
# 1. Solo online MOPD distillation (unified 6-character base)
python scripts/train_solo_distill.py --help

# 2. Solo PPO (SpireNet v2.0 recipe)
python scripts/train_solo_ppo.py --help

# 3. Multiplayer M1 multi-seat distillation (warm-start from solo student)
python scripts/train_mp_m1.py --help

# 4. Multiplayer M2 CTDE PPO (SpireNet v2.0 recipe)
python scripts/train_mp_m2.py --help

# 5. Batched 1–4 seat multiplayer evaluation & paired M2 milestone gate
python scripts/eval_mp.py --help
python scripts/eval_mp_gate.py --help
```

Recommended hyperparameters are recorded in `configs/*.json`, [`docs/recipes/solo_spirenet_ppo.md`](docs/recipes/solo_spirenet_ppo.md), and [`docs/recipes/mp_m2_spirenet_ppo.md`](docs/recipes/mp_m2_spirenet_ppo.md).

---

## Mod-Ready Inference Server, Co-op Roles & Steam Workshop

```python
from spire_coop.inference import CoopPolicy, PolicyConfig

policy = CoopPolicy.from_checkpoint(
    "/path/to/mp_student_ema.pt",
    vocab_dir="/path/to/spirenet/host/vocab",
    config=PolicyConfig(device="cpu", comm_enabled=True, enable_wait=True, temperature=0.0),
)

# From MultiplayerEnv:
decision = policy.predict_observation(seat_obs, cycle_ban=ban)
# Or directly from a raw SpireHost Frame (e.g., streamed from a future game mod):
decision = policy.predict_frame(raw_frame, acting_seat=1, n_seats=2, comm_enabled=True, wait_legal=True)
print(decision.action_index, decision.is_wait, decision.top_k[:3])
```

### Local Loopback Server (`spire-coop-mod-server`)

The server automatically detects checkpoint format (`mp_spire_student/1` for M1/M2 or `team_global_b2/1` for Global B2):

```bash
spire-coop-mod-server \
  --port 19042 \
  --checkpoint /path/to/local_checkpoint.pt \
  --vocab-dir /path/to/local_vocab \
  --device auto \
  --allow-compat-vocab
```

- **Global B2 (`team_global_b2/1`)**: Scores every active combat seat's actions from a single absolute-seat frame with `team_features` and native combat `WAIT` (`--no-global-wait` to disable).
- **`--device auto`**: Probes CUDA with a tiny kernel before loading — uses `cuda` (`bf16` on SM ≥ 8.0, `fp16` on older CUDA) on Windows/Linux NVIDIA GPUs, and falls back cleanly to `cpu` (`fp32`) on macOS (Apple Silicon CPU outperforms MPS on batch-1 frames) or driver errors.
- **Human-Lead Co-op Assist (default ON)**: AI partners wait for human seats to vote first (`--human-first-grace-s 20`), follow human map and shared-event votes (`--no-follow-human`), and avoid claiming treasure relics already voted for by teammates (`--no-avoid-treasure-collision`).
- **Host vs. Friends (4-Player Steam P2P Sync)**: Only the **host** needs the local Python inference server and model weights. Vanilla friends can join co-op lobbies with **zero mods installed** (`affects_gameplay: false`); friends who subscribe to `SpireCoop` + `BaseLib` on Steam Workshop automatically subscribe at run start and receive live probability cards/bars directly from the host over BaseLib Steam P2P with **zero Python, zero GPU, and zero local weights** (host privacy controlled via `mp_share_advice_mode`: `"team_all"` / `"own_seat"` / `"off"`; targeted unicast only, zero crashes in mixed lobbies).
- **External Model Weight Hosting**: Neither this repository nor Steam Workshop packages distribute `.pt` / `.e2ew` weights or `vocab.json` / `catalog.json`. Bring your own locally trained/downloaded weights and verify SHA-256 checksums externally.

See [`docs/MOD_INTEGRATION.md`](docs/MOD_INTEGRATION.md), [`docs/WORKSHOP_RELEASE.md`](docs/WORKSHOP_RELEASE.md) (Workshop packaging & independent mod rename checklist), and [`docs/MULTIPLAYER_ADVICE_SYNC.md`](docs/MULTIPLAYER_ADVICE_SYNC.md) (4-player Steam P2P advice sync design).

---

## Key Results (Ascension 10, Real C# SpireHost)

*(Summary metrics from internal evaluation reports; model weights are not distributed.)*

### Multiplayer Cooperative Win Rates (1–4 Seats, Random 6-Char Lineups, `n=200` Paired Seeds / Seat Count)

| Model | 1-Seat (`s1`) | 2-Seat (`s2`) | 3-Seat (`s3`) | 4-Seat (`s4`) | Notes |
|---|---:|---:|---:|---:|---|
| SpireNet Teachers (per-seat solo teachers, zero-shot) | 87.0% | 41.0% | — | 51.3% | Zero-shot, no comm/WAIT |
| Solo 41M Student (zero-shot) | 86.0% | 30.0% | — | 37.4% | Zero-shot solo base |
| Solo B2 12.3M Student (zero-shot) | 83.5% | 39.0% | 35.2% | 32.0% | Zero-shot solo base |
| **M1 Multi-Seat Distillation (`MultiSeatSpireStudent`, 4M, `comm_on`)** | **79.0%** | **47.2%** | **51.0%** | **61.5%** | **+8.2 / +15.8 / +29.5 pp vs B2; +6.2 / +10.2 pp vs teachers (`s2`/`s4`)** |
| M2 CTDE PPO Run 2 (`T=0.5`, WAIT enabled, partial resume) | 77.0% | **47.5%** | — | — | Validated `T=0.5` sampling fix |
| M2 CTDE PPO Run 3 (`1M`–`2M`, WAIT enabled) | 80.5% | 42.0% | — | 57.8% | Led to SpireNet v2.0 Run 4 recipe (~5× faster learner) |

### Solo Base Win Rates (`blind1000[200:400]`, 6 Characters × 200 Seeds = 1,200 Runs)

| Model | Overall | Ironclad | Silent | Defect | Regent | Necrobinder | Fool |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6× SpireNet Teachers (19M each, raw greedy) | 85.17% | 86.5% | 90.0% | 92.0% | 85.5% | 82.0% | 75.0% |
| Unified Solo Student Stage B (41M MOPD, 70.6M) | 81.08% | 88.5% | 87.5% | 87.0% | 80.5% | 78.5% | 64.5% |
| Unified Solo Student B2 (`b2f40` 12.3M, 70.6M) | **82.25%** | **92.0%** | 84.5% | 85.0% | 82.5% | 79.5% | **70.0%** |

> **What did not work (not included as code)**: Early solo PPO at `T=1.0` collapsed rollout win rate by 20–28 pp and regressed greedy performance (−8.5 pp); full-game binary `{0,1}` fork GRPO / multi-world relabeling suffered from an information-theoretic SNR floor (~14 pp SE at 8 worlds) and degenerated into global sharpening. Key lessons were folded into the SpireNet v2.0 solo & M2 PPO recipes (see [`docs/recipes/solo_spirenet_ppo.md`](docs/recipes/solo_spirenet_ppo.md)).

---

## Testing & Repository Hygiene

```bash
# Fast deterministic unit, readiness, inference API, and repo-hygiene suite (no SpireHost or weights needed)
OMP_NUM_THREADS=1 pytest -m "not real_host and not real_weights and not cuda"

# Optional real SpireHost + real weights E2E smoke tests (solo + multiplayer)
OMP_NUM_THREADS=1 SPIRE_HOST_CMD=/path/to/run_spirehost.sh \
  SPIRE_VOCAB=/path/to/vocab.json SPIRE_CATALOG=/path/to/catalog.json \
  SPIRE_SOLO_CKPT=/path/to/solo.pt SPIRE_MP_CKPT=/path/to/mp.pt \
  pytest tests/e2e/test_real_host_smoke.py -v

# Pre-commit / public-release guardrail
python3 scripts/check_repo_hygiene.py
```

See [`docs/TESTING.md`](docs/TESTING.md) and [`docs/SECURITY_REVIEW.md`](docs/SECURITY_REVIEW.md).

---

## License

MIT License — Copyright (c) 2026 the spire-coop authors. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
