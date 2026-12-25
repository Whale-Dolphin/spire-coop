# Steam Workshop Release Playbook & Mod Integration Checklist

Players install BaseLib and SpireCoop through Steam Workshop. Hosts independently run the Python launcher from GitHub Releases. The mod must never spawn a process. Friends receiving advice need only the mods. Generate the vocabulary and catalog locally as described in the [model card](MODEL_CARD.md).

## Workshop build

Build with `dotnet build mod/SpireCoop/SpireCoop.csproj -c Release -p:SpireCoopWorkshop=true -p:SpireCoopSkipDeploy=true` using the normal game and SpireHost references. Stage only this build of SpireCoop.dll for Steam. The Workshop build shows a selectable HTTPS address and copies it on request. It never launches the desktop companion. Keep its item ID and upload receipt with the private workspace for updates.

## Build GitHub assets locally

Use a fresh directory outside this checkout and the same Python environment as training. The script runs Workshop checks before archiving. It never uploads. Inspect the DLL and source, verify the release tag and repository URL in manifest.json, then check SHA256SUMS. The launcher ZIP contains Python sources and requires Python 3.11+, SpireNet and the project dependencies. Only the mod ZIP belongs in the game. Omitting the checkpoint produces a local-weights-only launcher.

```sh
bash scripts/build_release.sh --dll SpireCoop.dll --manifest SpireCoop.json --conf-template SpireCoop.conf.template --checkpoint step.pt --out-dir ../release-v0.1.0
```

> **Release Guardrail**: Never upload to Steam Workshop, never `git push`, and never publish weights without explicit owner sign-off. All scripts in this repository only perform **local staging and dry-run verification**.

---

## 1. Compliance & Hygiene Redlines

Every Steam Workshop upload and public GitHub commit MUST satisfy all rules below (enforced automatically by `scripts/package_workshop.sh` and `scripts/check_repo_hygiene.py`):

| Category | Strictly Forbidden (NEVER include) | Allowed in Workshop Package |
|---|---|---|
| Model weights | `*.pt`, `*.pth`, `*.ckpt`, `*.e2ew`, `*.safetensors`, `*.onnx`, `*.pkl` | None (hosted externally or user-supplied) |
| Game & third-party binaries | `sts2.dll`, `GodotSharp.dll`, `0Harmony.dll`, `BaseLib.dll`, `BaseLib.pck`, `SpireHost*.dll` | Compiled mod `.dll` only (with `mp-core` merged into one DLL) |
| Game-derived data | `vocab.json`, `catalog.json`, `fair-localization-*.json`, `*.spob`, `*.jsonl`, `*.log` | None (exported locally from user's legal copy of STS2) |
| STS2 ModManager manifest rule | Multiple `.json` files in `<ModDir>/` | **Exactly 1 `.json`** (`<ModId>.json`); config ships as `<ModId>.conf.template` |
| Secrets & personal info | Personal filesystem paths, emails, API/proxy tokens, `.vdf` with local paths | Generic placeholders (`<ModId>.conf.template`, `NOTICE.txt`, `LICENSE.txt`) |
| Upstream MIT attribution | Removing copyright notices from Spire Mentor or SpireNet/SpireHost | Full `LICENSE.txt` + `NOTICE.txt` inside the packaged mod folder |

---

## 2. Host vs. Friend Role Split & Model Hosting

### 2.1 Co-op Role Split

| Role | What to Install | Local Python / GPU / Weights? | What They Get |
|---|---|---|---|
| **Host (房主)** | Subscribe **BaseLib** (`3737335127`) + this Mod; run `spire-coop-mod-server` (`127.0.0.1:19042`, `--device auto`) | **Yes** (Windows CUDA auto-detected; Apple Silicon / CPU auto-falls back to fp32 CPU) | AI teammates (1–3 seats), Global B2 native combat wait, human-first co-op assist, host native HUD / team advice view |
| **Friends — Vanilla (无 Mod 好友)** | **Nothing** (base game only) | **No** | Can join the host's co-op lobby with AI partners (`affects_gameplay: false`); zero mod warnings or desync |
| **Friends — Viewer (装 Mod 零配置好友)** *(implemented via BaseLib P2P; see `MULTIPLAYER_ADVICE_SYNC.md`)* | Subscribe **BaseLib** (`3737335127`) + `SpireCoop` | **No** (zero Python, zero weights, zero GPU) | Automatically subscribes on run start, receives live host-computed action probabilities & team advice over Steam P2P (`BaseLib` custom messaging), and renders native HUD overlays |

### 2.2 Supported Models & Inference Runtime (`spire-coop-mod-server`)

- **Global B2 (`team_global_b2/1`)**: Single-frame, absolute-seat team model with `team_features` and native combat `WAIT` (`--no-global-wait` to disable). Scores all active seats' actions simultaneously so AI partners naturally defer to whichever teammate (human or AI) has the strongest play.
- **M1 / M2 Multi-Seat Student (`mp_spire_student/1`)**: Ego-frame relative-seat model with `comm_on` / `comm_off` graceful degradation and optional `--enable-wait`.
- **Automatic Device Selection (`--device auto`)**: Probes CUDA with a tiny kernel (`embedding_bag` + `index_add` + `matmul`) before loading weights:
  - Windows / Linux NVIDIA GPU: uses `cuda` with `bf16` (Ampere SM ≥ 8.0) or `fp16` (older CUDA) autocast; gracefully falls back to `cpu` if driver/OOM fails.
  - macOS / CPU-only hosts: uses `cpu` (`fp32`, `cpu_threads = min(2, cpu_count // 2)`), which outperforms MPS on batch-1 frames (~21–25 ms p50 on Apple Silicon).
- **Human-Lead Co-op Assist (`coop_assist`, enabled by default)**:
  - Partners wait for human seats to vote first on map travel, shared events, and treasure relics (`mp_m1_human_first_wait_s` / `--human-first-grace-s`).
  - Partners follow human map & shared-event votes (`--no-follow-human` to disable) and avoid claiming treasure relics already voted for by another seat (`--no-avoid-treasure-collision` to disable).

### 2.3 External Model Weight Hosting

Because neither Steam Workshop nor this Git repository distributes `.pt` weights:

1. **Distribution options**:
   - **Self-trained weights** (trained cleanly from scratch or from licensed data): host separately on Hugging Face Hub or GitHub Releases (outside the git tree), accompanied by a `SHA256SUMS.txt` file and exact `vocab_hash` / STS2 game version metadata.
   - **Teacher-distilled weights**: verify upstream teacher weight license status before any public upload. If upstream teacher weights have no redistribution license, keep distilled student weights private / bring-your-own only and document reproduction commands instead.
2. **Local verification**: Users place downloaded weights outside `<game>/mods/` (e.g., `C:\sts2_ai\ckpts\`) and pass `--checkpoint` + `--vocab-dir` (+ `--allow-compat-vocab` across append-only game vocab updates) to `spire-coop-mod-server`.

---

## 3. Unified Mod Migration (`mod/SpireCoop/`, v0.1.0)

The legacy standalone `mod/Sts2AiMp.*` codebase has been removed and replaced by the unified Single-Player + Multiplayer **`mod/SpireCoop/`** (`SpireCoop` `0.1.0`) source tree, which integrates all unified HUD/bugfixes plus BaseLib 4-player Steam P2P live advice sync. Ready-to-paste Steam Workshop descriptions (including full open-source attribution) live in [`WORKSHOP_DESCRIPTION_ZH.md`](WORKSHOP_DESCRIPTION_ZH.md) and [`WORKSHOP_DESCRIPTION_EN.md`](WORKSHOP_DESCRIPTION_EN.md).

### 3.1 Key Capabilities & Bug Fixes Present Only in `mp-unified/spire-mentor-mod/`

| Area | Files in `mp-unified/spire-mentor-mod/` | What Changed vs. Legacy `Sts2AiMp.*` |
|---|---|---|
| **Unified native HUD & partner intent board** | `SimHud.cs` (+612 lines), `SimToolbar.cs`, `PartnerIntent.cs`, `ZhText.Partner.cs`, `SimCoachPanel.cs` | Native in-game HUD overlays, top-K ranked probabilities, partner status/next-move/recent-history panel (`mp_partner_history_n`), toolbar toggle & `Shift+F4` view cycling |
| **Multiplayer advice views (`ai` / `ai_and_me` / `me` / `all`)** | `MpTeamView.cs`, `MpM1/MpM1AdviceMapper.cs`, `MpM1/SimMpM1Advisor.cs`, `mp-core/Advisor/MpM1AdviceMapping.cs`, `SpireMentorModConfig.cs` | Separate view settings for runs with AI partners (`mp_advice_view`) vs. all-human co-op (`mp_advice_view_humans`), including team-best and teammate move projections for Global B2 |
| **Global B2 native combat wait (`global_actions`)** | `MpM1/Execution/PartnerBrainController.cs` (+574/−13), `MpM1/Encoding/ClientDecisionBuilder.cs`, `MpM1/Encoding/ClientObsEncoder.cs`, `mp-core/Protocol/{InferenceClient,ProtocolMessages}.cs`, `mp-core/Perspective/SeatPerspectiveFilter.cs` | Negotiates `global_actions` in `HELLO`, encodes all active combat seats' actions, respects `mp_m1_global_wait` and server `wait_for`, and wakes partners on teammate action/end-turn events (`MpSyncObserverPatches.cs`) |
| **Human-first vote gate** | `mp-core/Coordination/HumanFirstVoteGate.cs`, `MpM1/Execution/PartnerBrainController.cs` | Sends `human_seats` metadata and gates AI partner votes on map/shared-event/treasure screens up to `mp_m1_human_first_wait_s` |
| **Shop exit sync fix (`ExitingMerchantRoomMessage`)** | `MpM1/Execution/SyncedActionDispatcher.cs` (`L358`) | Sends `ExitingMerchantRoomMessage { Location = CurrentLocation }` when an AI partner leaves a shop so the room advances cleanly |
| **Single-button Proceed / Confirm fix** | `MpM1/SimMpM1Advisor.cs` (`L50-L72`), `MpM1/Patches/CardSelectPromptCapture.cs` (`NeedConfirm`) | Directly resolves single-button UI-only screens (empty rewards Proceed, single-Proceed exits, card-select confirmation preview) so autoplay/advisor never stalls |
| **Map `"nodes"` screen-state key fix** | `MpM1/MpM1AdviceMapper.cs` (`L710`) | Reads `screen.State["nodes"]` (falling back to `"options"`) so map travel markers and probabilities align with the live map UI |
| **M1 server auto-launch & lifecycle fix** | `MpM1/MpM1ServerProcess.cs`, `MpM1ServerRules.cs`, `SimShutdown.cs`, `SimConfig.cs` | Auto-starts `mp_m1_server_cmd` when `mp_m1_port` is not already listening, adopts Windows child processes into Job Object / Unix watchdog, rotates logs, retries up to `MaxRestarts`, and stops cleanly on game exit |
| **Single-DLL compilation (`mp-core` merged)** | `SpireMentor.csproj` | Compiles `mp-core/**/*.cs` directly into the main mod DLL because STS2's ModLoader fails to resolve a secondary `Sts2AiMp.Core.dll` from a mod folder |

### 3.2 File-Level Diff Summary (`Sts2AiMp.*` vs. `mp-unified`)

- **`mp-core/` vs. `mod/Sts2AiMp.Core/`**:
  - **Added**: `Advisor/MpM1AdviceMapping.cs` (436 lines), `Coordination/HumanFirstVoteGate.cs` (137 lines)
  - **Modified**: `Config/ModSettings.cs` (+8), `Perspective/SeatPerspectiveFilter.cs` (+24), `Protocol/InferenceClient.cs` (+12/−1), `Protocol/ProtocolMessages.cs` (+20)
  - **Unchanged**: `Coordination/PartnerCharacters.cs`, `Coordination/VoteKeys.cs`, `Coordination/WaitCoordinator.cs`, `Protocol/WireCodec.cs`
- **`MpM1/` vs. `mod/Sts2AiMp.Mod/`**:
  - **Added**: `IVirtualPartnerPeer.cs`, `LocalAdvisorPromptTracker.cs`, `MpM1AdviceMapper.cs`, `MpM1ServerProcess.cs`, `SimMpM1Advisor.cs`, `SimMpM1Runtime.cs`
  - **Modified**: `Encoding/ClientDecisionBuilder.cs`, `Encoding/ClientObsEncoder.cs`, `Encoding/SpireHostShims.cs`, `Execution/PartnerBrainController.cs`, `Execution/PartnerChoiceResolver.cs`, `Execution/SyncedActionDispatcher.cs`, `Patches/CardSelectPromptCapture.cs`, `Patches/MpSyncObserverPatches.cs`
  - **Replaced by upstream Spire Mentor host files** (in `mp-unified` root): `Entry/ModEntry.cs` → `MainFile.cs`; `Lobby/Partner*.cs` → `SimAiPartner*.cs`; `Transport/*` → `SimAiPartnerTransport.cs`
  - **New root helper files in `mp-unified`**: `MpTeamView.cs`, `PartnerIntent.cs`, `MpM1ServerRules.cs`, `ZhText.Partner.cs` (+ unit tests `MpM1ServerRulesTests.cs`, `PartnerIntentTests.cs`, `tests/mp-core-tests/`, `tests/mp-decision-parity/`)

---

## 4. Independent Mod Rename & Reversion Checklist (Example: `SpireCoop` / `0.1.0`)

To publish on Steam Workshop as an **independent mod** that does **not** collide with upstream `SpireMentor` (Workshop ID `3821016481`), every identity anchor below MUST be renamed consistently before building the release DLL:

| # | Anchor | Current Value (`mp-unified`) | Target Value (Example) | Files to Update |
|---|---|---|---|---|
| 1 | **Mod ID & Harmony ID** | `ModId = "SpireMentor"`, `new Harmony(ModId)` | `ModId = "SpireCoop"` | `MainFile.cs` (`L30`, `L59`), `<ModId>.json` (`"id"`) |
| 2 | **Mod Version** | `ModVersion = "0.11.10"` | `ModVersion = "0.1.0"` | `MainFile.cs` (`L35`), `<ModId>.json` (`"version"`) |
| 3 | **Assembly & Project Name** | `SpireMentor.csproj` (`<AssemblyName>SpireMentor</AssemblyName>`, `<RootNamespace>SpireMentor</RootNamespace>`) | `SpireCoop.csproj` (`<AssemblyName>SpireCoop</AssemblyName>`, optional root namespace keep or rename to `SpireCoop`) | `SpireCoop.csproj`, deploy target folder `$(ModsPath)SpireCoop/`, dynamic assembly name `"SpireCoop.NetHosts"` in `SimAiPartnerTransport.cs` (`L565`) |
| 4 | **Manifest JSON** | `SpireMentor.json` (`id: "SpireMentor"`, `name: "Spire Mentor"`, `author: "spire-mentor"`) | `SpireCoop.json` (`id: "SpireCoop"`, `name: "SpireCoop"`, `author: "spire-coop"`, `version: "0.1.0"`, `has_dll: true`, `has_pck: false`, `affects_gameplay: false`, `dependencies: [{ "id": "BaseLib", "min_version": "3.4.7" }]`, `min_game_version: "0.114.0"`) | `SpireCoop.json` (ensure old `SpireMentor.json` is NOT in output dir) |
| 5 | **Config File & Template** | `SpireMentor.conf` / `SpireMentor.conf.template` | `SpireCoop.conf` / `SpireCoop.conf.template` | `SimConfig.cs` (`ConfigFileName`, `TemplateFileName`, CLI flags `--spire-coop-*` or keep compat), `MpM1/SimMpM1Runtime.cs` (error strings), `SimHelp.cs`, `ZhText.Hud.cs`, `ZhText.Coach.cs` |
| 6 | **AppData Directory** | `%LOCALAPPDATA%\SpireMentor\` (config, `mp_m1_server.log`, snapshots, state copy, workbench link) | `%LOCALAPPDATA%\SpireCoop\` | `SimConfig.cs`, `MpM1/MpM1ServerProcess.cs`, `SimAdvisorProcess.cs`, `SimSnapshots.cs`, `SimStateCopy.cs`, `SimWorkbenchLink.cs` |
| 7 | **BaseLib ModConfig Registration** | `ModConfigRegistry.Register(MainFile.ModId, _instance)` (`user://mod_configs/SpireMentor.cfg`) | Automatically follows `MainFile.ModId` → `user://mod_configs/SpireCoop.cfg`; rename class/labels to `SpireCoopModConfig` and settings display strings | `SpireMentorModConfig.cs` → `SpireCoopModConfig.cs`, `MainFile.cs`, `MpTeamView.cs`, `SimHud.cs`, `SimActions.cs`, `SimMode.cs`, `SimAiPartner.cs` |
| 8 | **Godot CanvasLayer & UI Prefix** | `layer.Name.StartsWith("SpireMentor")` (`SimUiHide.cs:45`), badge/help title `"Spire Mentor"` | `"SpireCoop"` prefix for CanvasLayers, badge text, help dialog, and log prefix `[SpireCoop]` | `SimUiHide.cs`, `SimHud.cs`, `SimToolbar.cs`, `SimHelp.cs`, `ZhText.*.cs`, `MpM1/IVirtualPartnerPeer.cs` |
| 9 | **Coexistence & Scope Decision** | Currently bundles solo `:9002` coach + multiplayer `:19042` | Decide whether `SpireCoop` is multiplayer-only (coexists safely with Workshop `SpireMentor`) or unified solo+multiplayer (document conflict warning if both are enabled) | `MainFile.cs`, `SimAdvisor.cs`, Workshop description |
| 10 | **BaseLib Dependency** | Compile against real Workshop `BaseLib.dll` (`>= 3.4.7`, NEVER `BaseLibStub`) | Declare in `SpireCoop.json` (`dependencies`) AND Steam Workshop Required Items (`3737335127`); never ship `BaseLib.dll` | `SpireCoop.csproj`, `SpireCoop.json`, `configs/workshop_build_item.vdf.template` |
| 11 | **MIT Upstream Attribution** | `LICENSE` + `NOTICE` | Ship `LICENSE.txt` and `NOTICE.txt` inside the Workshop folder crediting **Spire Mentor** (Copyright (c) 2025–2026 Thomas Friedel, MIT) and **SpireNet / SpireHost** (Copyright (c) 2026 YuuLuo, MIT), plus **BaseLib** (Alchyr, external dependency) | `NOTICE`, `LICENSE`, `scripts/package_workshop.sh` |

> **Critical**: If the renamed mod keeps any `ICustomMessage` types for P2P advice sync (`docs/MULTIPLAYER_ADVICE_SYNC.md`), finalize their namespace (`SpireCoop.Networking.*`) **before** v0.1.0 release because BaseLib hashes `Type.FullName` to derive the wire message ID!

---

## 5. Packaging & Dry-Run Workflow

### Step 1: Build Release DLL (Against Real `BaseLib.dll` + Publicized `sts2.dll`)

Build with `-c Release` and verify that `mp-core` is compiled directly into `<ModId>.dll` (single DLL). Never package a build compiled against `BaseLibStub`.

### Step 2: Assemble & Verify Workshop Content Locally

```bash
./scripts/package_workshop.sh \
  --dll /path/to/build/Release/net9.0/SpireCoop.dll \
  --manifest /path/to/mod/SpireCoop.json \
  --conf-template /path/to/mod/SpireCoop.conf.template \
  --out-dir "$HOME/sts2_workshop_dist"
```

The script automatically:
1. Validates `<ModId>.json` fields (`id`, `name`, `version`, `has_dll`, `BaseLib` dependency).
2. Copies only `<ModId>.dll`, `<ModId>.json`, `<ModId>.conf.template`, `NOTICE.txt`, and `LICENSE.txt` into `$HOME/sts2_workshop_dist/content/<ModId>/`.
3. Enforces **0** forbidden extensions/files (`.pt`, `sts2.dll`, `0Harmony.dll`, `BaseLib.dll`, `vocab.json`, `catalog.json`, `.pdb`, `.spob`), **0** personal paths in text files, **exactly 1** `.json` manifest, and total size under cap.
4. Prints file byte sizes and SHA-256 checksums.

### Step 3: Prepare Workshop Upload Config (Do Not Upload Until Signed Off)

Two supported uploaders for *Slay the Spire 2* (AppID `2868840`):

- **Option A — `steamcmd +workshop_build_item`**:
  1. Copy `configs/workshop_build_item.vdf.template` to a path **outside** this repository (e.g., `$HOME/sts2_workshop_dist/workshop_build_item.vdf`).
  2. Fill in `contentfolder` (`$HOME/sts2_workshop_dist/content`), `previewfile` (PNG/JPG `< 1 MB`), `title`, `description` (`< 8,000` UTF-8 bytes), and set `"visibility" "2"` (Hidden/Private) for initial testing.
  3. After owner approval:
     ```bash
     steamcmd +login <steam_user> +workshop_build_item "$HOME/sts2_workshop_dist/workshop_build_item.vdf" +quit
     ```
  4. On the newly created Steam Workshop page, open **Add/Remove Required Items** and add **BaseLib** (`3737335127`), then record the assigned `publishedfileid` for future updates.

- **Option B — Mega Crit Official `sts2-mod-uploader`**:
  - Uses a workspace containing `content/`, `image.png` (`< 1 MB`), `workshop.json` (which can declare required Workshop item `3737335127` directly), and `mod_id.txt`.
  - Keep `workshop-workspace/` and `mod_id.txt` out of public commits unless you want the Workshop ID tracked.

---

## 6. Pre-Upload Verification Checklist

- [ ] `python3 scripts/check_repo_hygiene.py` exits with `0` (`0 hygiene/security violations`).
- [ ] `pytest tests/mod_bridge -q` and unit suite pass with `0` failures.
- [ ] `scripts/package_workshop.sh` passes cleanly and output folder contains **only** `<ModId>.dll`, `<ModId>.json`, `<ModId>.conf.template`, `NOTICE.txt`, `LICENSE.txt`.
- [ ] Built DLL tested in real STS2 client with Workshop **BaseLib** (`3737335127`): BaseLib settings page opens, AI partner lobby works, multiplayer advisor HUD works, and `godot.log` shows zero `MissingMethodException` / `FieldAccessException`.
- [ ] First Workshop upload uses `"visibility" "2"` (Hidden/Private) and is verified via Steam subscription before switching to Public.
- [ ] BaseLib (`3737335127`) is linked as a Required Item on the Steam Workshop page.
