// SimConfig.cs -- SpireMentor runtime configuration.
//
// Port note: new file, not present in the donor (zhiyue/sts2-rl-agent bridge_mod),
// which hardcoded its port/character/timeouts. Modeled loosely on
// refs/STS2MCP McpMod.LoadPort()'s "read JSON next to the DLL, write a default
// if missing" idiom.
//
// Reads SpireMentor.conf (JSON). Read precedence: next to SpireMentor.dll first
// (dev machines and the climb tooling keep their existing conf), else
// %LOCALAPPDATA%\SpireMentor (the only place a packaged install under Program
// Files can write -- GH #380). All fields are optional; missing/invalid
// fields fall back to defaults. When BOTH exist the mod-dir one wins and the
// ignored path is printed as an error -- README.txt sends users to the
// %LOCALAPPDATA% file, so a leftover mod-dir conf otherwise makes their edits
// look inert. If neither file exists, a copy of SpireMentor.conf.template is
// written to %LOCALAPPDATA%\SpireMentor so the user has something to edit; the
// mod dir is never written.

using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Serialization;
using Godot;

namespace SpireMentor;

public sealed class SimConfig
{
    private const string ConfigFileName = "SpireCoop.conf";
    private const string TemplateFileName = "SpireCoop.conf.template";

    public int Port { get; private set; } = 9002;
    public string Character { get; init; } = "Ironclad";
    public int Ascension { get; init; } = 0;
    public string? Seed { get; init; } = null;
    public int NumRuns { get; init; } = 1;
    public bool SpeedPatches { get; init; } = true;

    /// <summary>
    /// The mod's UI language: "auto" (default) follows the game's language
    /// (Simplified Chinese when the game runs in it, else English); "en" /
    /// "zh" force one (L10n.cs).
    /// </summary>
    public string Language { get; init; } = "auto";

    /// <summary>
    /// Per-request wait for an agent decision, in seconds. 0 means wait
    /// indefinitely. Per the real-game-bridge plan, this NEVER triggers a
    /// random/default fallback action -- on expiry we just log and keep
    /// waiting for the same decision. It only controls log/watchdog cadence.
    /// </summary>
    public int AgentTimeoutSeconds { get; init; } = 0;

    /// <summary>
    /// Arm autopilot at boot: the AI drives the main menu, Embarks and plays
    /// the whole run by itself (it only ENGAGES once an agent connects -- see
    /// SimRuntime.AutopilotEngaged).
    ///
    /// Defaults to FALSE, which is also what SpireMentor.conf.template ships.
    /// The mod must never take the controls off someone who did not ask for
    /// it: a packaged install used to boot armed, and since the advisor
    /// auto-launches and IS an agent, starting the game started a run
    /// (reported 2026-08-08 by the first outside tester). Every sweep and
    /// climb driver writes this flag explicitly (tools/ascension_climb.py),
    /// so the unattended lane is unaffected by the default.
    /// </summary>
    public bool AutoStart { get; private set; } = false;

    /// <summary>
    /// Hands-free coached run: once a run is live, hand it from autopilot to
    /// the ADVISOR lane and arm autoplay, exactly as pressing F8 then F7
    /// would. Default false.
    ///
    /// This is the advisor lane's only regression harness. F7 is reachable
    /// solely by hotkey, so before this existed nothing could exercise
    /// `SimScreenAdvice.Describe()` without a human at the keyboard -- which
    /// is how six separate F7 stalls shipped together (2026-08-06), every one
    /// of them reproducible within ten minutes of an unattended run.
    ///
    /// Pair it with `auto_start=true` (SimAutoSlayer drives the main menu and
    /// Embark, then blocks harmlessly at the first decision because no bridge
    /// client is connected) and a fast advisor command, e.g.
    /// `--sims 8 --boss-sims 8`, which makes the play terrible and the screen
    /// coverage quick. Never use a run recorded this way for anything that
    /// measures play quality.
    /// </summary>
    public bool AdvisorAutoplay { get; private set; } = false;

    /// <summary>
    /// Where F7 autoplay stops and hands the decision back to the player
    /// (GH #874; see AutoplayPause.cs). `"unsupported"` = every decision the
    /// advisor flags as not really its own (`advice.hand_back`: the unranked
    /// first-option pick, a borrowed head, an advisor error) plus the screens
    /// the mod answers blind (the crystal sphere). Any other entry is an
    /// event id / `advice_for` / screen name to always play yourself, e.g.
    /// `"unsupported, Neow"`. Empty = never pause.
    ///
    /// Read <see cref="EffectivePauseOn"/>, not this: `advisor_autoplay` is
    /// unattended and forces it empty, so a climb or a regression run can
    /// never wait for a player who is not there.
    /// </summary>
    public IReadOnlyList<string> PauseOn { get; init; } = AutoplayPause.Default;

    /// <summary><see cref="PauseOn"/> as it applies to this launch.</summary>
    [JsonIgnore]
    public IReadOnlyList<string> EffectivePauseOn => AutoplayPause.Effective(PauseOn, AdvisorAutoplay);

    /// <summary>
    /// Resume the run already in progress instead of starting a new one:
    /// SimAutoSlayer clicks the main menu's Continue button (visible and
    /// enabled exactly when a resumable `current_run.save` exists,
    /// NMainMenu.cs:710) and skips character select, the ascension panel and
    /// the seed override entirely -- the saved run already fixes all three.
    ///
    /// This exists because a wedge is not always the advisor's fault. The game
    /// itself can lock up (a render loop that spits `Parameter "particles" is
    /// null` at 30 MB/s and never advances a room, floor 13, 2026-08-06), and
    /// the only cure is killing the process. Without resume that costs the
    /// whole run -- at ~45 min a run, on a ladder that needs 35 wins, that is
    /// the difference between a climb and a treadmill. The game writes
    /// `current_run.save` on every room transition, so the loss is one room.
    ///
    /// Falls back to a normal new run when there is nothing to continue, so a
    /// driver may set it unconditionally on a retry.
    /// </summary>
    public bool ResumeRun { get; init; } = false;

    /// <summary>
    /// Which singleplayer mode an auto-started run uses: "standard" (default),
    /// "blitz" or "dread" (v0.113.0+: that mode's screen of the singleplayer
    /// submenu, the same route as the game's own `BlitzRunLauncher`). Exists
    /// so the live test lane can play those modes unattended; on a build
    /// without them the start fails loudly instead of quietly playing a
    /// standard run.
    /// </summary>
    public string GameMode { get; init; } = "standard";

    /// <summary>True when <see cref="GameMode"/> asks for a Blitz run.</summary>
    public bool IsBlitz => string.Equals(GameMode?.Trim(), "blitz", StringComparison.OrdinalIgnoreCase);

    /// <summary>True when <see cref="GameMode"/> asks for a Dread run.</summary>
    public bool IsDread => string.Equals(GameMode?.Trim(), "dread", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// The game's FastModeType applied at run start: "instant" (skip
    /// animations entirely — same as the dev-console `instant` command,
    /// InstantConsoleCmd.cs; best for experiments), "fast", or "normal".
    /// Default "instant".
    /// </summary>
    public string FastMode { get; init; } = "instant";

    /// <summary>
    /// Whole-game speed (<c>Engine.TimeScale</c>) applied at run start,
    /// clamped by <see cref="SimSpeed"/> to [0.1, 8.0].
    /// Default 1.0 = untouched, which is the historical behaviour.
    ///
    /// Applied ONLY in Autopilot. In Advisor/Off a human is watching, and
    /// their speed is theirs to choose from the slider or F9/F10 — the
    /// unattended lane must not reach in and retune it.
    ///
    /// This is worth having because roughly 63% of a climb run's wall-clock
    /// is the game animating, not the search thinking (measured over runs
    /// 032/033: MCTS accounts for 37%, and it runs in another process where
    /// TimeScale cannot reach it). That caps the achievable speed-up near
    /// 1.9x however high this goes.
    ///
    /// It stacks with the two Autopilot multipliers — CustomScaledWait x0.1
    /// and Spine animations x5 — so at 4.0 the game's internal settle-waits
    /// run ~40x shorter than vanilla. Run 046 crashed with an access
    /// violation in the Spine animation path while a hand-set 4.0 was in
    /// effect (issue 15), n=1 and unattributed. Raise it deliberately, and
    /// watch refusals as well as crashes.
    /// </summary>
    public double TimeScale { get; init; } = 1.0;

    /// <summary>
    /// Phase 1b: when true, the mod does NOT auto-select a character/
    /// ascension/seed from this config at run start. Instead, once a client
    /// connects and no run is active, it sends a "run_config" message
    /// (available characters, max_ascension, and these config values as
    /// "defaults") and blocks indefinitely (never-guess policy, see
    /// SimAgentGate.cs) for a client "start_run" action naming the exact
    /// character/ascension/seed to use. Default false -- old auto-start
    /// behavior (character/ascension/seed straight from this config,
    /// no negotiation) is unchanged when this is off.
    /// </summary>
    public bool ClientRunConfig { get; init; } = false;

    /// <summary>
    /// Testing cheat: when &gt; 0, the player's max HP and current HP are set
    /// to this value right after the run starts (e.g. 999 so a weak/random
    /// agent survives deep enough to exercise late screens). 0 = off.
    /// NOTE: cheated runs are useless for eval/parity — gate this out of any
    /// experiment that measures win rate or compares against the headless sim.
    /// </summary>
    public int DebugPlayerHp { get; init; } = 0;

    /// <summary>
    /// Phase 4: whether the in-game HUD (SimHud.cs) renders autopilot
    /// annotations -- a persistent status chip plus per-hand-card score
    /// labels, driven by the optional "annotations" object any inbound
    /// action may carry (see PROTOCOL.md "annotations"). Purely visual/
    /// fire-and-forget; never affects gameplay. When false,
    /// SimHud.ApplyAnnotations is a no-op -- the annotations lane is inert
    /// (advisor-mode advice, which does not ride on actions, is governed by
    /// the BaseLib settings page instead). Default true.
    /// </summary>
    public bool Overlay { get; init; } = true;

    /// <summary>
    /// Show "With AI partners" in the multiplayer host menu (SimAiPartnerMenu;
    /// docs/plans/2026-11-05-ai-coop-partners.md), the lobby's "Add AI
    /// partner" tiles and the settings' AI-partner section. On by default:
    /// a player finds the feature without editing this file; `false` hides
    /// all three. `--spire-mentor-ai-partners N` shows them regardless.
    /// </summary>
    public bool AiPartnersMenu { get; init; } = true;

    /// <summary>
    /// Mod-side stall limit, in seconds, replacing the game's hard-coded
    /// 30-second AutoSlay watchdog fuse (AutoSlayConfig.watchdogTimeout is
    /// static readonly — not patchable). A keep-alive loop feeds the game's
    /// fuse while REAL progress happened within this window and stops
    /// feeding it when progress stops, so a true wedge still aborts within
    /// stall_timeout_seconds + 30. The 2026-08-02 live sweep showed
    /// near-misses up to 25.2 s (game-over screen handling) against the
    /// stock 30 s fuse. Values below 30 are clamped to 30.
    /// </summary>
    public int StallTimeoutSeconds { get; init; } = 300;

    /// <summary>
    /// Frame-rate cap applied WHILE an unattended agent/advisor think is in
    /// flight (see SimThinkFps.cs), released as soon as the answer arrives.
    /// The searches run in another process on this same machine, and
    /// rendering an idle decision screen at full rate starves them (~5x
    /// single-threaded throughput on this host, the dominant term in boss
    /// fight wall-clock). The game's own background mode uses MaxFps=30 for
    /// the same idea. 0 disables. Never engages for an attended session:
    /// only the autopilot gate and the advisor_autoplay lane call in.
    /// </summary>
    public int ThinkFps { get; init; } = 10;

    /// <summary>
    /// Per-run wall-clock cap, in minutes (was a hard-coded 60). Honest
    /// beliefdraw searches think 30-120 s per combat decision; a deep
    /// 400+-decision run legitimately exceeds an hour, and hitting the cap
    /// records a spurious "terminated". The stall guard above is what
    /// catches wedges — this cap is only the absolute backstop.
    /// </summary>
    public int RunTimeoutMinutes { get; init; } = 360;

    /// <summary>
    /// TEST TOOLING ONLY: the advisor brain for this session, <c>"search"</c>
    /// or <c>"instinct"</c> (PROTOCOL.md section 5, v5.2), for the player's
    /// seat and the AI partners alike; null = absent, Instinct with the
    /// search as its fallback, as for every player (AdvisorBrainRules).
    /// From the conf's <c>advisor_brain</c> (tools/ascension_climb.py
    /// --advisor-brain writes it), with this launch's
    /// <c>--spire-mentor-brain</c> over it (ApplyCommandLine; two instances
    /// share this conf). Nothing in game reads or changes it: the in-game
    /// switch is gone, and what an older version's switch saved lives in
    /// BaseLib's file, never here. Any other value is ignored with a log line
    /// (AdvisorBrainRules.ParseConf), never guessed.
    /// </summary>
    public string? AdvisorBrain { get; set; } = null;

    /// <summary>
    /// Unified multiplayer M1 AI (both AI partner brain and local multiplayer
    /// advisor via local Python inference server on 127.0.0.1:&lt;mp_m1_port&gt;).
    /// Unused in solo runs (solo keeps :9002 Instinct/search untouched).
    /// </summary>
    public bool MpM1Enabled { get; init; } = true;
    public int MpM1Port { get; init; } = 19042;
    public string MpM1VocabDir { get; init; } = "";
    public bool MpM1CommMode { get; init; } = true;
    public bool MpM1EnableWait { get; init; } = false;
    public int MpM1ResetFlags { get; init; } = 15131;
    public bool MpM1L3SelfCheck { get; init; } = false;
    public string MpM1FrameDumpDir { get; init; } = "";
    public int MpM1InferenceTimeoutMs { get; init; } = 10000;
    /// <summary>mp_m1_human_first_wait_s: on map / shared event / treasure relic votes an AI
    /// partner waits up to this many seconds for every human to vote first; 0 = off.</summary>
    public double MpM1HumanFirstWaitS { get; init; } = 30;
    /// <summary>mp_m1_global_wait: offer WAIT in combat when the server negotiated the global
    /// action table (team_global_b2/1), even with mp_m1_enable_wait off.</summary>
    public bool MpM1GlobalWait { get; init; } = true;
    /// <summary>Auto-start of the M1 server (mp_m1_server_autostart / _cmd /
    /// _args / _log; MpM1/MpM1ServerProcess.cs). Empty cmd = connect only.</summary>
    public MpM1ServerConfig MpM1Server { get; init; } = MpM1ServerConfig.Default;

    /// <summary>Multiplayer "Advice view" (mp_advice_view: "ai" | "ai_and_me" | "all" in a
    /// run with AI teammates; mp_advice_view_humans: "me" | "all" in an all-human co-op
    /// run; mp_partner_history_n). Null = key absent, null or not one of those words:
    /// the in-game setting (SpireMentorModConfig, saved by BaseLib) stands; a value
    /// here overrides that setting at every launch.</summary>
    public string? MpAdviceView { get; init; }
    public string? MpAdviceViewHumans { get; init; }
    public int? MpPartnerHistoryN { get; init; }

    /// <summary>Host 4-player Steam P2P advice sync scope: "team_all" (default) | "own_seat" | "off".</summary>
    public string MpShareAdviceMode { get; init; } = "team_all";
    /// <summary>Client opt-in to receive live P2P advice snapshots from Host (zero Python/GPU required).</summary>
    public bool MpReceiveHostAdvice { get; init; } = true;

    public static readonly SimConfig Instance = ApplyCommandLine(Load());

    /// <summary>
    /// Per-instance overrides from the game's command line (SimMp): two game
    /// instances on one machine (the co-op test lane) share this conf, so the
    /// dummy partner's port and hands-free autoplay come from its own
    /// arguments.
    /// </summary>
    private static SimConfig ApplyCommandLine(SimConfig config)
    {
        if (SimMp.PortOverride is int port)
        {
            GD.Print($"[SpireMentor] --spire-mentor-port {port} overrides port {config.Port}");
            config.Port = port;
        }
        if (SimMp.FastMpLaunch && config.AutoStart)
        {
            // The game's --fastmp drives the menus into a co-op lobby; the
            // autopilot would click Singleplayer over it.
            GD.Print("[SpireMentor] --fastmp: auto_start ignored");
            config.AutoStart = false;
        }
        if (SimMp.AutoplayOverride)
        {
            GD.Print("[SpireMentor] --spire-mentor-autoplay: hands-free advisor autoplay");
            config.AdvisorAutoplay = true;
        }
        if (SimMp.BrainOverride is string rawBrain)
        {
            // Over the conf's advisor_brain: the instances of a co-op test
            // share one conf.
            config.AdvisorBrain = AdvisorBrainRules.ToolingOverride(rawBrain, config.AdvisorBrain);
            if (AdvisorBrainRules.ParseConf(rawBrain) is string brain)
            {
                GD.Print($"[SpireMentor] --spire-mentor-brain {brain}: every seat asks for {brain} this launch (test tooling)");
            }
            else
            {
                GD.PrintErr($"[SpireMentor] --spire-mentor-brain \"{rawBrain}\" is not \"search\" or \"instinct\"; ignored.");
            }
        }
        return config;
    }

    private static SimConfig Load()
    {
        try
        {
            string? modDir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
            string? modPath = modDir != null ? Path.Combine(modDir, ConfigFileName) : null;
            // Resolved in its own try: AppDataDir() creates the directory, and
            // GetFolderPath returns "" when LocalApplicationData is not mapped
            // -- which makes CreateDirectory target the CWD (the install dir)
            // and throw under Program Files. That must not cost us a perfectly
            // readable mod-dir conf, which is what the unattended lane writes.
            string? appDataPath = null;
            try
            {
                appDataPath = Path.Combine(SimAdvisorProcess.AppDataDir(), ConfigFileName);
            }
            catch (Exception ex)
            {
                GD.PrintErr(
                    $"[SpireMentor] %LOCALAPPDATA%\\SpireMentor is unusable ({ex.Message}); " +
                    $"only a {ConfigFileName} next to the DLL can be read.");
            }
            // Mod-dir conf wins when present (back-compat: this dev machine and
            // the ascension-climb tooling write/back up that file); packaged
            // installs only ever have the %LOCALAPPDATA% one.
            string? configPath = null;
            if (modPath != null && File.Exists(modPath))
            {
                configPath = modPath;
                if (appDataPath != null && File.Exists(appDataPath))
                {
                    // Loud, because README.txt points users at the
                    // %LOCALAPPDATA% file: a mod-dir conf left behind by an
                    // earlier install, a dev deploy or the climb tooling makes
                    // every edit they make there look simply inert.
                    GD.PrintErr(
                        $"[SpireMentor] TWO {ConfigFileName} files exist. Using {configPath} and " +
                        $"IGNORING {appDataPath} -- delete the former if you meant to edit the latter.");
                }
            }
            else if (appDataPath != null && File.Exists(appDataPath))
            {
                configPath = appDataPath;
            }
            if (configPath == null)
            {
                if (appDataPath != null)
                {
                    TryWriteDefaultConfig(modDir, appDataPath);
                }
                return new SimConfig();
            }
            GD.Print($"[SpireMentor] Loading config from {configPath}");

            string content = File.ReadAllText(configPath);
            using JsonDocument doc = JsonDocument.Parse(content);
            JsonElement root = doc.RootElement;
            var defaults = new SimConfig();

            return new SimConfig
            {
                Port = ReadInt(root, "port", defaults.Port),
                Character = ReadString(root, "character", defaults.Character),
                Ascension = ReadInt(root, "ascension", defaults.Ascension),
                Seed = ReadNullableString(root, "seed", defaults.Seed),
                NumRuns = ReadInt(root, "num_runs", defaults.NumRuns),
                SpeedPatches = ReadBool(root, "speed_patches", defaults.SpeedPatches),
                Language = ReadString(root, "language", defaults.Language),
                AgentTimeoutSeconds = ReadInt(root, "agent_timeout_seconds", defaults.AgentTimeoutSeconds),
                AutoStart = ReadBool(root, "auto_start", defaults.AutoStart),
                AdvisorAutoplay = ReadBool(root, "advisor_autoplay", defaults.AdvisorAutoplay),
                PauseOn = AutoplayPause.FromJson(root, "pause_on", defaults.PauseOn),
                ResumeRun = ReadBool(root, "resume_run", defaults.ResumeRun),
                GameMode = ReadString(root, "game_mode", defaults.GameMode),
                FastMode = ReadString(root, "fast_mode", defaults.FastMode),
                TimeScale = ReadDouble(root, "time_scale", defaults.TimeScale),
                ClientRunConfig = ReadBool(root, "client_run_config", defaults.ClientRunConfig),
                DebugPlayerHp = ReadInt(root, "debug_player_hp", defaults.DebugPlayerHp),
                Overlay = ReadBool(root, "overlay", defaults.Overlay),
                AiPartnersMenu = ReadBool(root, "ai_partners_menu", defaults.AiPartnersMenu),
                StallTimeoutSeconds = ReadInt(
                    root, "stall_timeout_seconds", defaults.StallTimeoutSeconds),
                ThinkFps = ReadInt(root, "think_fps", defaults.ThinkFps),
                RunTimeoutMinutes = ReadInt(
                    root, "run_timeout_minutes", defaults.RunTimeoutMinutes),
                AdvisorBrain = ReadAdvisorBrain(root),
                MpM1Enabled = ReadBool(root, "mp_m1_enabled", defaults.MpM1Enabled),
                MpM1Port = ReadInt(root, "mp_m1_port", defaults.MpM1Port),
                MpM1VocabDir = ReadString(root, "mp_m1_vocab_dir", defaults.MpM1VocabDir),
                MpM1CommMode = ReadBool(root, "mp_m1_comm_mode", defaults.MpM1CommMode),
                MpM1EnableWait = ReadBool(root, "mp_m1_enable_wait", defaults.MpM1EnableWait),
                MpM1ResetFlags = ReadInt(root, "mp_m1_reset_flags", defaults.MpM1ResetFlags),
                MpM1L3SelfCheck = ReadBool(root, "mp_m1_l3_self_check", defaults.MpM1L3SelfCheck),
                MpM1FrameDumpDir = ReadString(root, "mp_m1_frame_dump_dir", defaults.MpM1FrameDumpDir),
                MpM1InferenceTimeoutMs = ReadInt(root, "mp_m1_inference_timeout_ms", defaults.MpM1InferenceTimeoutMs),
                MpM1HumanFirstWaitS = ReadDouble(root, "mp_m1_human_first_wait_s", defaults.MpM1HumanFirstWaitS),
                MpM1GlobalWait = ReadBool(root, "mp_m1_global_wait", defaults.MpM1GlobalWait),
                MpM1Server = MpM1ServerConfig.FromJson(root),
                MpAdviceView = ReadChoice(root, "mp_advice_view", "ai", "ai_and_me", "all"),
                MpAdviceViewHumans = ReadChoice(root, "mp_advice_view_humans", "me", "all"),
                MpPartnerHistoryN = ReadNullableInt(root, "mp_partner_history_n"),
                MpShareAdviceMode = ReadString(root, "mp_share_advice_mode", defaults.MpShareAdviceMode),
                MpReceiveHostAdvice = ReadBool(root, "mp_receive_host_advice", defaults.MpReceiveHostAdvice),
            };
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[SpireMentor] Failed to load {ConfigFileName}: {ex.Message}. Using defaults.");
            return new SimConfig();
        }
    }

    private static void TryWriteDefaultConfig(string? modDir, string configPath)
    {
        try
        {
            // The template ships in the mod dir (read-only is fine); the
            // editable copy goes to %LOCALAPPDATA%\SpireMentor, which is
            // writable without elevation on a default Steam install.
            string? templatePath = modDir != null ? Path.Combine(modDir, TemplateFileName) : null;
            if (templatePath != null && File.Exists(templatePath))
            {
                File.Copy(templatePath, configPath);
            }
            else
            {
                File.WriteAllText(configPath, JsonSerializer.Serialize(new SimConfig(),
                    new JsonSerializerOptions { WriteIndented = true }));
            }
            GD.Print($"[SpireMentor] Created default config at {configPath}");
        }
        catch (Exception ex) when (ex is UnauthorizedAccessException or IOException)
        {
            GD.Print($"[SpireMentor] No config found at {configPath}; using built-in defaults ({ex.Message})");
        }
    }

    /// <summary>`advisor_brain`, or null when absent / null / not a brain.</summary>
    private static string? ReadAdvisorBrain(JsonElement root)
    {
        string? raw = ReadNullableString(root, "advisor_brain", null);
        string? brain = AdvisorBrainRules.ParseConf(raw);
        if (brain == null && !string.IsNullOrWhiteSpace(raw))
        {
            GD.PrintErr($"[SpireMentor] advisor_brain \"{raw}\" is not \"search\" or \"instinct\"; ignored (Instinct, the search as its fallback).");
        }
        else if (brain != null)
        {
            GD.Print($"[SpireMentor] advisor_brain \"{brain}\" from the conf (test tooling): every seat asks for {brain} this session.");
        }
        return brain;
    }

    private static int ReadInt(JsonElement root, string name, int fallback) =>
        root.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.Number && el.TryGetInt32(out int v)
            ? v
            : fallback;

    private static double ReadDouble(JsonElement root, string name, double fallback) =>
        root.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.Number &&
        el.TryGetDouble(out double v)
            ? v
            : fallback;

    private static bool ReadBool(JsonElement root, string name, bool fallback) =>
        root.TryGetProperty(name, out JsonElement el) &&
        (el.ValueKind == JsonValueKind.True || el.ValueKind == JsonValueKind.False)
            ? el.GetBoolean()
            : fallback;

    /// <summary>The key's string when it is one of <paramref name="choices"/>, else null.</summary>
    private static string? ReadChoice(JsonElement root, string name, params string[] choices) =>
        ReadNullableString(root, name, null) is string v && Array.IndexOf(choices, v) >= 0 ? v : null;

    private static int? ReadNullableInt(JsonElement root, string name) =>
        root.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.Number && el.TryGetInt32(out int v)
            ? v
            : null;

    private static string ReadString(JsonElement root, string name, string fallback) =>
        root.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.String
            ? el.GetString() ?? fallback
            : fallback;

    private static string? ReadNullableString(JsonElement root, string name, string? fallback) =>
        root.TryGetProperty(name, out JsonElement el)
            ? (el.ValueKind == JsonValueKind.String ? el.GetString() : null)
            : fallback;
}
