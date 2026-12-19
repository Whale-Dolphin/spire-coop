# spire-coop

**Multiplayer Cooperative AI for *Slay the Spire 2* (with Solo Base)**

[简体中文](README.zh-CN.md)

`spire-coop` is a PyTorch training, evaluation, and inference codebase for **1–4 seat cooperative *Slay the Spire 2* agents** built on top of a unified 6-character solo base model, paired with the unified single-player + multiplayer **`SpireCoop`** in-game mod:

- **Unified Solo Base (`SpireToE2EStudent`, 70.6M params)**: native SpireHost tokenization + 6-layer SwiGLU Transformer covering all 6 characters (`IRONCLAD`, `SILENT`, `DEFECT`, `REGENT`, `NECROBINDER`, `FOOL`).
- **Multiplayer Cooperative Models (`Global B2` & `M1/M2`)**: supports both single-frame team-wide **Global B2 (`team_global_b2/1`)** with native combat `WAIT` and ego-frame **M1/M2 (`mp_spire_student/1`)**.
- **Unified Single-Player + Multiplayer In-Game Mod (`mod/SpireCoop/`, v0.1.0)**: single-player advisor/coach/autoplay + 2–4 player AI teammates + unified native HUD (`AI only` / `AI + me` / `Global` views) + **4-player Steam P2P live advice sync** via BaseLib (only the host runs the local Python inference server; subscribed friends see live team probabilities with zero Python, zero GPU, and zero local weights).
- **Local Co-op Inference Server (`spire-coop-mod-server`)**: loopback TCP (`127.0.0.1:19042`) with `--device auto` (probed CUDA `bf16`/`fp16` on Windows/Linux, automatic `fp32` CPU fallback on macOS/CPU hosts) and **human-lead co-op assist** (AI partners wait for human players to vote first, follow human map/shared-event votes, and avoid claiming treasure relics already picked by teammates).

> **Disclaimer**: *Slay the Spire 2* is copyright Mega Crit Games. This project is independent and **not affiliated with or endorsed by Mega Crit Games**. This repository contains **no game assets, no game binaries/DLLs, no `catalog.json`, and no trained model weights**.
>
> **Mod Compatibility Note**: `SpireCoop` is a unified single-player + multiplayer mod derived from `Spire Mentor`. **Do not enable `SpireCoop` and upstream `Spire Mentor` at the same time** in the game's mod list.

---

## Latest Results (Ascension 10, Real C# SpireHost)

### Multiplayer Cooperative Win Rates (1–4 Seats, Random 6-Character Lineups, `n=200` Seeds / Seat Count)

| Model | 1-Seat (`s1`) | 2-Seat (`s2`) | 3-Seat (`s3`) | 4-Seat (`s4`) |
|---|---:|---:|---:|---:|
| **M1 Multi-Seat (`MultiSeatSpireStudent`, `comm_on`)** | **79.0%** | **47.2%** | **51.0%** | **61.5%** |

### Solo Base Win Rates (`blind1000[200:400]`, 6 Characters × 200 Seeds = 1,200 Runs)

| Model | Overall | Ironclad | Silent | Defect | Regent | Necrobinder | Fool |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Unified Solo Student B2 (70.6M)** | **82.25%** | **92.0%** | **84.5%** | **85.0%** | **82.5%** | **79.5%** | **70.0%** |

- Interactive card-pick / rest / matchup statistics (1,000 runs per character): **[sts2-card-book](https://yf-cheng.com/sts2-card-book/)**
- Earlier exploration runs and ablation history are archived in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Download & Installation Guide

- **Option 1 — Steam Workshop (Recommended for Players & Co-op Friends)**
  1. Subscribe to **[BaseLib](https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127)** (`>= 3.4.7`, required dependency).
  2. Subscribe to **SpireCoop** on Steam Workshop *(Workshop link will be added once published)*.
  3. **Co-op Friends**: Ready out of the box — join the host's lobby to view live team probabilities via Steam P2P with zero Python, zero GPU, and zero local weights.
- **Option 2 — GitHub Releases (Manual Mod Install & Model Weights)**
  1. Download the latest `SpireCoop` release archive from **[GitHub Releases](https://github.com/Whale-Dolphin/spire-coop/releases)** and extract `SpireCoop/` into `<Slay the Spire 2>/mods/SpireCoop/` (alongside `BaseLib`).
  2. **Hosts** running AI teammates or local inference also download the model weights from the Release page (with SHA-256 verification) and start `spire-coop-mod-server` locally.

---

## Repository Structure

```text
spire-coop/
├── src/spire_coop/
│   ├── config.py                # Env-var & CLI path resolution (zero hardcoded personal paths)
│   ├── models/                  # Backbone primitives, CleanGeneralMech, Solo & MultiSeat students, packed varlen paths
│   ├── runtime/                 # Frame utilities, fast worker IPC, teacher runners & shared-pool CUDA graph
│   ├── solo/                    # Solo distillation & PPO
│   ├── multiplayer/             # 1–4 seat cooperative AEC env, distillation & PPO
│   ├── evaluation/              # Solo & multiplayer evaluators, milestone gates & paired McNemar
│   ├── inference/               # Mod-ready `CoopPolicy` API (`Frame` / `SeatObservation` -> `PolicyDecision`)
│   └── mod_bridge/              # Local loopback inference server (`spire-coop-mod-server`, M1/M2 & Global B2)
├── configs/                     # Example env file, recipe JSONs, Workshop VDF template, and frozen seed-only eval panels
├── scripts/                     # CLI entrypoints, Workshop packaging & `check_repo_hygiene.py`
├── mod/SpireCoop/               # Unified Single+Multiplayer C# mod (`SpireCoop` 0.1.0, HUD + AI partners + BaseLib 4-player P2P sync)
├── infra/g4/                    # Remote Linux GPU / Colab G4 orchestration (reference only)
├── docs/                        # Architecture, Workshop release guide, P2P advice sync design, recipes & exploration log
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

# 5. Batched 1–4 seat multiplayer evaluation & paired milestone gate
python scripts/eval_mp.py --help
python scripts/eval_mp_gate.py --help
```

---

## Local Inference Server (`spire-coop-mod-server`)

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
- **Host vs. Friends (4-Player Steam P2P Sync)**: Only the **host** runs the local Python server and weights. Vanilla friends can join lobbies with zero mods (`affects_gameplay: false`); friends subscribed to `SpireCoop` + `BaseLib` automatically receive host-pushed live probabilities over Steam P2P (`mp_share_advice_mode`: `"team_all"` / `"own_seat"` / `"off"`).

See [`docs/MOD_INTEGRATION.md`](docs/MOD_INTEGRATION.md), [`docs/WORKSHOP_RELEASE.md`](docs/WORKSHOP_RELEASE.md), and [`docs/MULTIPLAYER_ADVICE_SYNC.md`](docs/MULTIPLAYER_ADVICE_SYNC.md).

---

## Testing & Repository Hygiene

```bash
# Fast deterministic unit, readiness, inference API, and repo-hygiene suite
OMP_NUM_THREADS=1 pytest -m "not real_host and not real_weights and not cuda"

# Pre-commit / public-release guardrail
python3 scripts/check_repo_hygiene.py
```

See [`docs/TESTING.md`](docs/TESTING.md) and [`docs/SECURITY_REVIEW.md`](docs/SECURITY_REVIEW.md).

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

## License

MIT License — Copyright (c) 2026 the spire-coop authors. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
