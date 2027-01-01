# spire-coop

**Multiplayer Cooperative AI for *Slay the Spire 2* (with Solo Base)**

[简体中文](README.zh-CN.md) · [**Subscribe on Steam Workshop**](https://steamcommunity.com/sharedfiles/filedetails/?id=3862771885)

`spire-coop` is a PyTorch training, evaluation, and inference codebase for **1–4 seat cooperative *Slay the Spire 2* agents** built on top of a unified 6-character solo base model, paired with the unified single-player + multiplayer **`SpireCoop`** in-game mod:

- **Unified Solo Base (`SpireToE2EStudent`, 70.6M params)**: native SpireHost tokenization + 6-layer SwiGLU Transformer covering all 6 characters (`IRONCLAD`, `SILENT`, `DEFECT`, `REGENT`, `NECROBINDER`, `FOOL`).
- **Multiplayer Cooperative Models (`Global B2` & `M1/M2`)**: supports both single-frame team-wide **Global B2 (`team_global_b2/1`)** with native combat `WAIT` and ego-frame **M1/M2 (`mp_spire_student/1`)**.
- **Multiplayer Cooperative In-Game Mod (`mod/SpireCoop/`, v0.1.7)**: 2–4 player co-op & 1P+AI-teammates rooms, unified native HUD (`AI only` / `AI + me` / `Global` views, **left-click draggable with double-click/right-click reset**), built-in bilingual launcher guidance & one-click download link copying, automatic in-game `vocab.json` + `catalog.json` export (no `.NET 9 SDK` or external `SpireHost` needed), and **4-player Steam P2P live advice sync** via BaseLib (only the host runs the local inference server; subscribed friends need zero Python, zero GPU, and zero weights).
- **Local Co-op Inference Server (`spire-coop-mod-server`)**: loopback TCP (`127.0.0.1:19042`) with `--device auto` (DirectML on Windows, CUDA first in CUDA-enabled environments, CPU on Mac) and **human-lead co-op assist** (AI partners wait for human players to vote first, follow human map/shared-event votes, and avoid claiming treasure relics already picked by teammates).

> **Disclaimer**: *Slay the Spire 2* is copyright Mega Crit Games. This project is independent and **not affiliated with or endorsed by Mega Crit Games**. This repository contains **no game assets, no game binaries/DLLs, no `catalog.json`, and no trained model weights**.
>
> **Already have Spire Mentor?** You can keep both subscriptions. In the game's Mods list, enable BaseLib and SpireCoop, disable Spire Mentor, then restart the game. To switch back, disable SpireCoop and enable Spire Mentor instead.
>
> SpireCoop includes the solo coach, HUD and autoplay based on Spire Mentor. Enabling both mods can cause overlapping panels, duplicate responses to F7 / F8 or competing card plays. Solo compatibility on `:9002` refers to the inference protocol. Changing ports cannot resolve the in-game conflicts.

---

## Download & Installation Guide (No Python Required — Self-Updating Portable Runtime)

### Co-op Friends (Zero Setup)
Subscribe to [BaseLib](https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127) (`>= 3.4.7`) and [**SpireCoop**](https://steamcommunity.com/sharedfiles/filedetails/?id=3862771885) on Steam Workshop, then join the host's lobby. **No Python, launcher, or model weights needed.**

### Hosting or adding AI teammates

Subscribe to [BaseLib](https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127) 3.4.7 or later. Download **one** package.

| Installation | Windows x64 | Mac Apple Silicon |
|---|---|---|
| Manual install with both models and your platform’s runtime | [Full 516 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Full-Windows-x64.zip) | [Full 469 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Full-Mac-arm64.zip) |
| [Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3862771885) host with local AI | [Workshop 516 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Workshop-Windows-x64.zip) | [Workshop 469 MB](https://spirecoop.yf-cheng.com/downloads/v0.1.7/SpireCoop-Workshop-Mac-arm64.zip) |

[GitHub backup downloads](https://github.com/Whale-Dolphin/spire-coop/releases/tag/v0.1.7)

- **Dread mode** now supports up to three AI partners. Host a multiplayer Dread lobby and select **Add AI partner**. Standard works as before. WC580 is unchanged. Win estimates are not calibrated for Dread.
- **Stuck starting after subscribing?** Let Steam finish updating, exit the game, extract the new Workshop ZIP and run the installer. It backs up incompatible generated tables. The main menu rebuilds them automatically. Diagnostics check token order, catalog consistency and the local AI response.
- **Remove local AI** by closing the game, waiting for the AI to exit, then double-clicking `Uninstall-SpireCoop.bat` (Windows) or `Uninstall-SpireCoop.command` (Mac) and confirming with Y. This removes the bundled runtime, models, launcher and matching Host add-on. It preserves the Mod, subscriptions, saves, settings, vocabulary backups and community data. Withdraw previously shared runs in Mod settings first if desired.
- Find the uninstaller in the extracted ZIP or in `%LOCALAPPDATA%\SpireCoop` on Windows or `~/Library/Application Support/SpireCoop` on Mac.


Both ZIPs include your platform’s runtime, WC580 and the win model. Wait for Steam to finish downloading BaseLib and any subscribed mods, then close the game. The Workshop installer checks for the Steam copy. Full also supports installing a local Mod without a SpireCoop subscription. AI setup needs no additional downloads.

Extract the entire ZIP. Double-click **`Install-SpireCoop.bat`** on Windows x64 or **`Install-SpireCoop.command`** on Apple Silicon Macs. Enable BaseLib and SpireCoop in the game. Wait at the main menu for vocabulary export and AI setup. The GitHub build can wake the local server. Workshop hosts should restart the game and enable the separate **SpireCoop Host** add-on after installation. Click **Start AI** on the main menu or toolbar, or add an AI teammate to start automatically. Guests only need BaseLib and the Workshop mod.

**Troubleshooting** · Rerun the installer to repair an interrupted installation. On the main menu select **Copy diagnostics** or double-click `Diagnose-SpireCoop.bat` (Windows) or `Diagnose-SpireCoop.command` (Mac) in the extracted folder. The report stays on your computer.

On Windows, the installer closes automatically on success. You can then delete the extracted folder. On Windows the auto-started AI waits up to five minutes for the first connection and exits about five seconds after the game disconnects.

Older launcher users should install the matching package once. Normal launches use local AI files. Reinstall from a newer ZIP to upgrade or pass `--check-updates` to opt in to an online check. The optional Step 112 cal4 estimate has not been recalibrated for WC580.

### Run data sharing

Uploads are off by default. With your agreement, newly started and completed runs with one human and AI teammates share versions, party, difficulty, outcome, seed, card order, combat states, actions and model predictions for community statistics and AI training. Data is retained at spirecoop.yf-cheng.com for 90 days. Pending uploads retry for up to 7 days. Choose **Decline** under Mod settings → Run data sharing to stop sharing and request deletion.

### AI team win estimate (off by default)

During co-op, open **SpireCoop → Win % → On** or enable **AI team win estimate (multiplayer)** under Panels → Settings. The next local co-op decision loads the model. The top-right badge estimates the team's chance of winning the entire run. Switching it off hides the number and stops new predictions. All four packages include the Step 112 cal4 critic. The Workshop subscription alone contains no weights.

Estimates run on the CPU in the background at most once every two seconds and expire after 30 seconds. Guests who only receive host advice need no AI runtime and do not receive this estimate. The training configuration used four seats. Treat other party sizes as experimental. Action probabilities are separate.

### Windows GPU support and card timing

| Hardware | What to expect |
| --- | --- |
| RTX 2060-class dedicated GPU or better | Suggested starting point with a recent desktop CPU. Individual models have not all been tested. |
| GTX 10/16 series or other DX12-capable NVIDIA, AMD Radeon or Intel GPUs | Try DirectML. Older drivers, integrated graphics and the default adapter on dual-GPU laptops can affect performance. |
| No usable DX12 adapter, unsupported DirectML driver or GPU initialization failure | CPU fallback. Older CPUs or several AI teammates may cause noticeable delays. Apple Silicon also defaults to CPU. |

The default Windows package uses CPU + [DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) without a separate CUDA install. **Target p95 ≤ 150 ms**. Typical card timing budgets are around 300 ms at normal speed and 150 ms in fast mode. Effects and speed settings vary. At 150–300 ms try normal speed. Above 300 ms, disable estimates or reduce AI seats. F7 also allows about 0.6 seconds to take control.

After starting the Windows launcher, search `%LOCALAPPDATA%\SpireCoop\launcher.log` for `Combat latency`. Every 30 uncached combat evaluations, p95 reports the time within which about 95% completed. Check several groups after warm-up. In a replay of 33 in-combat decisions on a Ryzen 7 7800X3D + RTX 5070 Ti with predictions and result caching disabled, median policy latency was about 42 ms using DirectML and 74–84 ms on CPU alone. These times exclude networking and animation.

#### In-Game Tips
- **Draggable HUD Panel**: Left-drag anywhere on the Global / Advice / AI teammates card to reposition it; double-click or right-click to snap back to default.
- **Automatic Vocab Hot-Alignment**: Launch the game or the launcher in either order — once *Slay the Spire 2* reaches the main menu, `SpireCoop.dll` automatically exports aligned `vocab.json` / `catalog.json` with no game restart needed.
- See [`docs/MOD_INSTALL_WINDOWS_ZH.md`](docs/MOD_INSTALL_WINDOWS_ZH.md) (Chinese setup & manual CUDA guide) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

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

# Global B2 (SPIRE_SOLO_CKPT for Solo initialization)
python scripts/train_global_sft.py --help
python scripts/train_global_ppo.py --help
python scripts/eval_global.py --help
python scripts/export_global_weights.py --help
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
- **`--device auto`** probes CUDA, DirectML, then CPU. The default Windows package uses DirectML. CUDA requires a CUDA-enabled PyTorch build.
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

## License

MIT License — Copyright (c) 2026 the spire-coop authors. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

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
