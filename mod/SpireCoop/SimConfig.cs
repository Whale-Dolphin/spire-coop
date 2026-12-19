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
    public bool SpeedPatches { get; init; } = true;

    /// <summary>
    /// The mod's UI language: "auto" (default) follows the game's language
    /// (Simplified Chinese when the game runs in it, else English); "en" /
    /// "zh" force one (L10n.cs).
    /// </summary>
    public string Language { get; init; } = "auto";




    /// <summary>
    /// Where F7 autoplay stops and hands the decision back to the player
    /// (GH #874; see AutoplayPause.cs). `"unsupported"` = every decision the
    /// advisor flags as not really its own (`advice.hand_back`: the unranked
    /// first-option pick, a borrowed head, an advisor error) plus the screens
    /// the mod answers blind (the crystal sphere). Any other entry is an
    /// event id / `advice_for` / screen name to always play yourself, e.g.
    /// `"unsupported, Neow"`. Empty = never pause.
    ///
    /// </summary>
    public IReadOnlyList<string> PauseOn { get; init; } = AutoplayPause.Default;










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

    /// <summary>Multiplayer "Advice view" (mp_advice_view: "ai" | "ai_and_me" | "all" in a
    /// run with AI teammates; mp_advice_view_humans: "me" | "all" in an all-human co-op
    /// run; mp_partner_history_n). Null = key absent, null or not one of those words:
    /// the in-game setting (SpireMentorModConfig, saved by BaseLib) stands; a value
    /// here overrides that setting at every launch.</summary>
    public string? MpAdviceView { get; init; }
    public string? MpAdviceViewHumans { get; init; }
    public int? MpPartnerHistoryN { get; init; }

    /// <summary>Host 4-player Steam P2P advice sync scope: "team_all" | "own_seat" | "off".
    /// Null = key absent / null: the in-game setting stands (SpireMentorModConfig); a value
    /// here overrides that setting at every launch.</summary>
    public string? MpShareAdviceMode { get; init; }
    /// <summary>Client opt-in to receive live P2P advice snapshots from a SpireCoop host.
    /// Null = the in-game setting stands.</summary>
    public bool? MpReceiveHostAdvice { get; init; }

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
                appDataPath = Path.Combine(SimAdvisorPaths.AppDataDir(), ConfigFileName);
            }
            catch (Exception ex)
            {
                GD.PrintErr(
                    $"[SpireCoop] %LOCALAPPDATA%\\SpireCoop is unusable ({ex.Message}); " +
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
                    if (File.Exists(appDataPath))
                    {
                        configPath = appDataPath;
                    }
                }
                if (configPath == null)
                {
                    return new SimConfig();
                }
            }
            GD.Print($"[SpireMentor] Loading config from {configPath}");

            string content = File.ReadAllText(configPath);
            using JsonDocument doc = JsonDocument.Parse(content);
            JsonElement root = doc.RootElement;
            var defaults = new SimConfig();

            return new SimConfig
            {
                Port = ReadInt(root, "port", defaults.Port),
                SpeedPatches = ReadBool(root, "speed_patches", defaults.SpeedPatches),
                Language = ReadString(root, "language", defaults.Language),
                PauseOn = AutoplayPause.FromJson(root, "pause_on", defaults.PauseOn),
                Overlay = ReadBool(root, "overlay", defaults.Overlay),
                AiPartnersMenu = ReadBool(root, "ai_partners_menu", defaults.AiPartnersMenu),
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
                MpAdviceView = ReadChoice(root, "mp_advice_view", "ai", "ai_and_me", "all"),
                MpAdviceViewHumans = ReadChoice(root, "mp_advice_view_humans", "me", "all"),
                MpPartnerHistoryN = ReadNullableInt(root, "mp_partner_history_n"),
                MpShareAdviceMode = ReadChoice(root, "mp_share_advice_mode", "team_all", "own_seat", "off"),
                MpReceiveHostAdvice = ReadNullableBool(root, "mp_receive_host_advice"),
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

    private static bool? ReadNullableBool(JsonElement root, string name) =>
        root.TryGetProperty(name, out JsonElement el) && el.ValueKind is JsonValueKind.True or JsonValueKind.False
            ? el.GetBoolean()
            : null;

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
