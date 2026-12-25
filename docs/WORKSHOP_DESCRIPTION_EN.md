[h1]SpireCoop — Unified Solo & Co-op AI Partners + Team Probability Coach for Slay the Spire 2[/h1]

[h2]AI team win estimate and hardware[/h2]
Enable AI team win estimate (multiplayer) in the HUD settings. Off by default. The next local co-op decision loads the critic. The top-right badge estimates the chance of winning the run, updated at most every two seconds in the background on CPU. Trained with four seats. Other party sizes are experimental. Host advice subscribers do not receive this local estimate.

Windows uses DirectML without CUDA. An RTX 2060-class GPU or better with a recent CPU is a suggested starting point. DX12-capable GTX 10/16, RTX, Radeon and Intel GPUs can try acceleration. Missing DX12 support or driver failures mean CPU fallback, which can feel slow on older hardware. Apple Silicon defaults to CPU.
Aim for warmed-up p95 ≤ 150 ms in Combat latency logs. Typical card timing is about 150 ms fast or 300 ms normal. Above 300 ms, try fewer AI seats and turn estimates off. One 7800X3D + RTX 5070 Ti replay of 33 in-combat decisions measured about 42 ms median policy latency with DirectML and 74–84 ms on CPU.

[b]SpireCoop[/b] is a unified [b]Single-Player + Multiplayer[/b] AI advisor and cooperative AI teammate mod for [i]Slay the Spire 2[/i]. It preserves the full solo Coach / Hints / Autoplay experience while adding 2–4 player neural AI teammates, team-wide joint probability views (Global B2 / M1), human-lead co-op assist, and [b]4-player Steam P2P live advice sync[/b].

[quote][b]Important Notes[/b]
• Independent open-source project; NOT affiliated with or endorsed by Mega Crit Games.
• This Workshop item contains [b]NO[/b] game assets, game DLLs, model weights, or game catalogs. Hosts run the local Python inference server from GitHub with their own weights.
• [b]Do NOT enable SpireCoop and upstream Spire Mentor at the same time[/b] (SpireCoop is a unified derivative of Spire Mentor).[/quote]

[h2]Key Features[/h2]
[list]
[*] [b]Unified Solo + Co-op Experience[/b]: Full solo Off / Coach (F5 peek) / Hints / Autoplay (F7), plus seamless multiplayer integration with the local loopback inference server (127.0.0.1:19042).
[*] [b]2–4 Player AI Teammates[/b]: Host can add 1–3 AI teammates in the multiplayer lobby across all 6 characters, with Global B2 native combat WAIT coordination ("wait for teammate to play X").
[*] [b]Unified Native Left-Column HUD & Views (Shift+F4, Draggable)[/b]:
    — [b]AI only[/b]: One native card per AI teammate with live probability bars (including explicit WAIT target rows) and recent action history;
    — [b]AI + me[/b]: Your own advice card on top (respecting Coach/Hints) with AI teammate cards directly below on the same team-wide probability scale;
    — [b]Global[/b]: One single unified card ranking the whole team's top next moves by joint probability;
    — [b]Draggable[/b]: Left-drag anywhere on the panel to reposition it; double-click or right-click to reset to default.
[*] [b]Human-Lead Co-op Assist (Default ON)[/b]: AI teammates wait for human players to vote first on maps, shared events, and treasure chests, follow human map/event picks, and avoid claiming relics already picked by teammates.
[*] [b]4-Player Steam P2P Live Advice Sync (Zero-Config for Friends)[/b]:
    — [b]Vanilla friends (no mods)[/b]: Can join host lobbies and play with AI teammates normally with zero crashes;
    — [b]Friends subscribed to SpireCoop + BaseLib[/b]: Zero Python, zero GPU, zero local weights required! Automatically subscribes at run start and displays live team probabilities pushed by the host over BaseLib Steam P2P (host privacy configurable via mp_share_advice_mode: team_all / own_seat / off).
[/list]

[h2]Requirements & Quick Start[/h2]
[list]
[*] [b]Required Workshop Dependency[/b]: [url=https://steamcommunity.com/sharedfiles/filedetails/?id=3737335127]BaseLib[/url] by Alchyr (>= 3.4.7)
[*] [b]Co-op Friends (view live probabilities)[/b]: Subscribe to BaseLib + SpireCoop only — ready out of the box.
[*] [b]Host / 1P + AI Teammates (Zero PowerShell, No Python, GPU Accelerated Auto-Init)[/b]:
    — On first launch, the in-game [b]Main Menu[/b] shows a setup card: click "Download Installer Script" to open [url=https://github.com/Whale-Dolphin/spire-coop/releases/latest]GitHub Releases[/url] directly in your browser;
    — Extract and [b]double-click[/b] Install-SpireCoop.bat (Windows, DirectML GPU acceleration for NVIDIA/AMD/Intel) or Install-SpireCoop.command (macOS) for one-time setup;
    — On every future launch, simply click "Add AI partner" in the lobby or enable Autoplay — SpireCoop wakes and initializes the local GPU engine automatically!
[/list]

[h2]Open-Source Projects Used & Attribution[/h2]
This project builds on and gratefully credits the following open-source projects (full MIT license texts included in LICENSE.txt and NOTICE.txt):
[list]
[*] [b][url=https://github.com/tfriedel/spire-mentor]Spire Mentor[/url][/b] — Thomas Friedel (MIT License)
    [i]How it is used[/i]: Base of the unified SpireCoop C# mod (solo coach/hints/autoplay HUD, virtual partner networking transport, lobby UI, localization, BaseLib settings UI) and Transformer backbone primitives in Python. Extended with unified multiplayer views, M1/Global B2 inference, human-lead assist, and BaseLib 4-player P2P sync.
[*] [b][url=https://github.com/YuuLuo/spirenet]SpireNet & SpireHost[/url][/b] — YuuLuo (MIT License)
    [i]How it is used[/i]: Headless SpireHost simulator and Python spire.* package for training, evaluation, and inference; compile-time linked SpireHost.Obs read-only observation encoding inside SpireCoop.dll.
[*] [b][url=https://github.com/Alchyr/BaseLib-StS2]BaseLib-StS2[/url][/b] — Alchyr (External Workshop Dependency 3737335127, not bundled)
    [i]How it is used[/i]: In-game ModConfig settings UI and in-run 4-player Steam P2P custom messaging (ICustomMessage / CustomMessageWrapper).
[*] [b][url=https://github.com/pardeike/Harmony]0Harmony / Lib.Harmony[/url][/b] — Andreas Pardeike (MIT License, game-provided, not bundled)
    [i]How it is used[/i]: Runtime hooks for HUD attachment, virtual partner transport, prompt observation, and multiplayer room exit sync.
[*] [b]PyTorch & NumPy[/b] — BSD-3 Licenses (External host Python runtime, not bundled)
    [i]How they are used[/i]: Local neural-network training, evaluation, and inference server on the host machine.
[/list]

Source code, training recipes & issues: [url=https://github.com/Whale-Dolphin/spire-coop]https://github.com/Whale-Dolphin/spire-coop[/url]
