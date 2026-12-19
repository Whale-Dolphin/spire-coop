// SpireMentorModConfig.cs -- BaseLib settings page for SpireMentor.
//
// Reachable from the main menu via BaseLib's "Mod Configuration" entry
// (BaseLib deliberately disables that entry while a run is in progress --
// ModConfigPatch.NSettingsScreen_OnSubmenuShown_Patch -- so mid-run control
// goes through SimHotkeys / the `spirementor` console command instead).
//
// Two kinds of options live here:
//
//   * [ConfigIgnore] LIVE PROXIES (AdvisorMode, GameSpeed) -- read/write the
//     runtime state directly and are never written to the BaseLib config
//     file. This is deliberate: SpireMentor.conf is the boot authority for the
//     sweep lane, and a persisted "advisor" or "0.5x speed" from a human
//     session must never leak into the next headless sweep.
//   * Persisted preferences (HUD toggles, advisor-launch settings) -- normal
//     BaseLib persistence to user://mod_configs/SpireMentor.cfg; they have no
//     effect on autopilot behavior.
//
// UI rows are hand-built in SetupConfigUI (instead of SimpleModConfig's
// auto-generation) because label/section text otherwise falls back to raw
// property names: BaseLib's loc lookup needs a settings_ui table shipped in
// a .pck, and SpireMentor deliberately has no .pck (see SpireMentor.csproj).

using System;
using System.Reflection;
using BaseLib.Config;
using BaseLib.Config.UI;
using BaseLib.Extensions;
using Godot;
using MegaCrit.Sts2.addons.mega_text;

namespace SpireMentor;

public sealed class SpireMentorModConfig : SimpleModConfig
{
    private static SpireMentorModConfig? _instance;

    // ------------------------------------------------------------------
    // Live proxies (never persisted).
    // ------------------------------------------------------------------

    /// <summary>
    /// Off &lt;-&gt; Advisor toggle. Turning it on while the mod booted in
    /// Autopilot (auto_start=true) STOPS the autopilot session and hands the
    /// game back -- see MainFile.StopAutopilot. Autopilot starts new runs
    /// only from the config file at launch; `spirementor attach` hands it the
    /// run in progress (MainFile.AttachAutopilot).
    /// </summary>
    [ConfigIgnore]
    public static bool AdvisorMode
    {
        get => SimRuntime.Mode == SimMode.Advisor;
        set
        {
            if (SimRuntime.Mode == SimMode.Autopilot)
            {
                MainFile.StopAutopilot();
            }
            if (value && SimRuntime.Mode != SimMode.Advisor)
            {
                SimRuntime.SetModeAndStyle(SimMode.Advisor, DefaultAdviceStyle);
                return;
            }
            SimRuntime.Mode = value ? SimMode.Advisor : SimMode.Off;
        }
    }

    /// <summary>
    /// Whole-game speed (Engine.TimeScale), live. Range copies the game's
    /// own debug clamp. Reading shows the actual current speed; writing
    /// applies immediately and is remembered (<see cref="LastGameSpeed"/>).
    /// </summary>
    [ConfigIgnore]
    [ConfigSlider(0.1, SimSpeed.Max, 0.1, Format = "{0:0.0}x")]
    public static double GameSpeed
    {
        get => SimSpeed.Current;
        set
        {
            SimSpeed.Apply(value);
            RememberSpeed();
        }
    }

    /// <summary>The speed the player set last (F9 / F10, the toolbar, this
    /// page, the console), applied when the game starts
    /// (<see cref="ApplyLastGameSpeed"/>). Not the speeds the mod sets itself
    /// (autobattle's 2x, the undo replay's fast-forward), and never applied in
    /// Autopilot or the advisor_autoplay harness: SpireMentor.conf's
    /// time_scale is theirs, so a human session's speed cannot leak into a
    /// sweep.</summary>
    public static double LastGameSpeed { get; set; } = 1.0;

    /// <summary>Keep the speed the player just set (any thread).</summary>
    public static void RememberSpeed()
    {
        double now = SimSpeed.Desired;
        if (Math.Abs(now - LastGameSpeed) > 1e-9)
        {
            LastGameSpeed = now;
            SaveSoon();
        }
    }

    /// <summary>At startup, after Register (BaseLib has loaded the saved
    /// value): the speed the player used last, in a human session only.</summary>
    public static void ApplyLastGameSpeed()
    {
        if (SimRuntime.Mode == SimMode.Autopilot || SimConfig.Instance.AdvisorAutoplay)
        {
            return;
        }
        double speed = Math.Clamp(LastGameSpeed, SimSpeed.Min, SimSpeed.Max);
        if (Math.Abs(speed - 1.0) > 1e-9)
        {
            SimSpeed.Apply(speed, showVfx: false);
            Logger.Log($"Game speed {speed:0.0}x, as last time (settings: Game speed).");
        }
    }

    // ------------------------------------------------------------------
    // Persisted preferences.
    // ------------------------------------------------------------------

    public static bool StartupTipShown { get; set; } = false;

    public static bool ShowHud { get; set; } = true;
    public static bool ShowRankedList { get; set; } = true;
    /// <summary>Rings + step numbers on the cards, potions, End Turn and
    /// screen picks the advice names (SimHighlights). The property keeps its
    /// old name so existing configs keep the player's choice.</summary>
    public static bool ShowCardLabels { get; set; } = true;

    /// <summary>The engine's own numbers: the score over each card and the
    /// eval / Q / W-L-T columns of the ranked list. Off: words and rings only.</summary>
    public static bool ShowNumbers { get; set; } = false;

    /// <summary>Map-node visit markers + projected route. Used to ride on
    /// ShowCardLabels (a naming mismatch users kept tripping over).</summary>
    public static bool ShowMapMarkers { get; set; } = true;

    public static bool ShowWinBar { get; set; } = true;

    /// <summary>Skip purely decorative combat effects (card trails, buff and
    /// debuff flashes) -- see SimReduceEffects. Visual only; takes effect for
    /// the next effect spawned.</summary>
    public static bool ReduceEffects { get; set; } = false;

    /// <summary>The panels sit in their own window, around the game (the
    /// Spire Mentor frame; Windows): the mod starts it when the game starts
    /// and whenever this is ticked (SimFrameLauncher). Closing that window
    /// unticks it. Not on the settings pages directly: they show
    /// <see cref="PanelsInOwnWindowLive"/>, which opens / closes it now.</summary>
    public static bool PanelsInOwnWindow { get; set; } = true;

    /// <summary>The settings pages' switch for <see cref="PanelsInOwnWindow"/>:
    /// shows whether the panels are in their own window right now.</summary>
    [ConfigIgnore]
    public static bool PanelsInOwnWindowLive
    {
        get => FrameLink.UiOutside;
        set => SimFrameLauncher.SetWanted(value, "Settings");
    }

    /// <summary>The page the panels' window shows. Blank = the bundled
    /// workbench's frame page on the advisor's control plane (:8079); dev:
    /// the Vite server, e.g. http://127.0.0.1:5199/frame.html.</summary>
    public static string FrameUrl { get; set; } = "";

    public static bool AdvisorAutoLaunch { get; set; } = true;

    /// <summary>Switch the coach on by itself at launch (see
    /// MainFile.CoachOnWhenReadyAsync), so enabling the mod in the game's mod
    /// list is the only step. Only from Off and only on Windows: Autopilot
    /// (auto_start, the sweep lane) and the advisor_autoplay harness keep
    /// their own startup paths, and the bundled advisor cannot start
    /// elsewhere.</summary>
    public static bool CoachOnAtLaunch { get; set; } = true;

    /// <summary>
    /// Persisted backing for <see cref="DefaultAdviceStyle"/>: true = Coach
    /// (nothing before you act), false = Hints. A tickbox because that is the
    /// control kind this page builds; the style is what the code reads.
    /// </summary>
    public static bool StartInCoachStyle { get; set; } = CoachStyle.CoachByDefault;

    /// <summary>The style the coach turns on in at launch (and from the
    /// settings tickbox). Default for a fresh config: Coach.</summary>
    [ConfigIgnore]
    public static AdviceStyle DefaultAdviceStyle => CoachStyle.FromDefaultFlag(StartInCoachStyle);

    /// <summary>The coach chip also confirms good turns and agreed choices
    /// with a small ✓ (default off: silence on good play).</summary>
    public static bool CoachShowGoodTurns { get; set; } = false;

    // No advisor-brain setting: Instinct is the only brain a player gets, with
    // the search as its fallback (AdvisorBrainRules). 0.11.7 and older saved
    // the Search / Instinct switch here as `AdvisorBrain`; BaseLib skips a
    // saved key no property claims and drops it on the next save, so an old
    // "search" is never read.

    // AI partners (co-op, experimental; docs/plans/2026-11-05-ai-coop-partners.md).
    // Read live by SimAiPartnerBrain, so a change applies from the next decision.

    /// <summary>The AI partner starts its turn only once every human player
    /// has played a card (or ended their turn).</summary>
    public static bool AiPartnerWaitForFirstPlay { get; set; } = false;

    /// <summary>The AI partner starts its turn only once every human player
    /// has ended theirs. Wins over <see cref="AiPartnerWaitForFirstPlay"/>.</summary>
    public static bool AiPartnerWaitForEndTurn { get; set; } = false;

    /// <summary>How long the AI partner holds a move its advisor says a
    /// human teammate's setup play would improve (Vulnerable on its target,
    /// block on it): <c>wait_for_ally</c>. 0 = never hold; "Partner go"
    /// (toolbar, Shift+F6) ends a hold early. Was AiPartnerAllyWaitSeconds (0-10 s,
    /// default 2.5): renamed so a saved 2.5 does not outlive the new default.</summary>
    [ConfigSlider(0.0, 60.0, 1.0, Format = "{0:0} s")]
    public static double AiPartnerSetupHoldSeconds { get; set; } = 10.0;

    /// <summary>The character each AI partner seat last played, by id
    /// ("SILENT,,DEFECT"; blank = the seat's default): set by clicking a
    /// partner's slot in the lobby (PartnerCharacters). Not on the settings
    /// page.</summary>
    public static string AiPartnerCharacters { get; set; } = "";

    // Multiplayer "Advice view" (MpAdviceViews, SimPartnerIntentPanel, SimMpM1Advisor).
    // SpireMentor.conf's mp_advice_view / mp_advice_view_humans / mp_partner_history_n
    // override these at launch when set (ApplyConfOverrides). Strings, not
    // enums: the settings rows are the mod's own cycle buttons (AddAdviceViewRows).

    /// <summary>Advice view in a run with AI teammates: "ai" | "ai_and_me" | "all".</summary>
    public static string MpAdviceViewWithAi { get; set; } = MpAdviceViews.WithAiDefault;

    /// <summary>Advice view in an all-human co-op run: "me" | "all".</summary>
    public static string MpAdviceViewHumans { get; set; } = MpAdviceViews.HumansDefault;

    /// <summary>How many recent actions per AI teammate the panel lists (0 = none).</summary>
    [ConfigSlider(0.0, PartnerIntentBoard.HistoryCap, 1.0, Format = "{0:0}")]
    public static double MpPartnerHistoryN { get; set; } = 5.0;

    /// <summary>The Spire Mentor badge's popover open / closed (SimToolbar).</summary>
    public static bool ToolbarExpanded { get; set; } = true;

    /// <summary>Where the player dragged the action log ("x,y", viewport
    /// pixels); blank = under the advice column, following it
    /// (LogPanelPlacement). Not on the settings page: dragging sets it,
    /// right-clicking the log's header clears it.</summary>
    public static string LogPanelPosition { get; set; } = "";

    /// <summary>Workbench page the toolbar's button opens. Blank = the
    /// bundled workbench the advisor hosts, else the dev one on :8077 (see
    /// SimWorkbenchLink).</summary>
    public static string WorkbenchUrl { get; set; } = "";

    /// <summary>Command line used to launch the Python advisor process.
    /// Empty = the built-in default (see SimAdvisorProcess, phase 8).</summary>
    public static string AdvisorCommand { get; set; } = "";

    /// <summary>Web origin of a BROWSER workbench allowed to reach the
    /// advisor's control plane (the live-game tree, live search and rewind
    /// of the browser-only build, GH #709) -- e.g.
    /// <c>https://your-workbench.example.com</c>. Blank = off: no web page can
    /// read the control plane, only the same-machine workbench proxy. Passed
    /// to the advisor as <c>--control-allow-origin</c>.</summary>
    public static string BrowserWorkbenchOrigin { get; set; } = "";

    /// <summary>Where "Report a bug" sends (SimBugReport): a workbench site
    /// whose <c>/intake/bugreport</c> stores reports. Blank = the site this
    /// build was packaged with, if any (a dev build has none, and saves
    /// reports to a file).</summary>
    public static string BugReportSite { get; set; } = "";

    // ------------------------------------------------------------------

    /// <summary>Debounced persist for edits made outside the BaseLib page
    /// (toolbar pill, mid-run settings panel) -- BaseLib itself only saves on
    /// submenu close and on quit.</summary>
    public static void SaveSoon() => _instance?.SaveDebounced();

    /// <summary>The AI-partner rows only show where the feature is on
    /// (SimAiPartnerMenu's opt-in).</summary>
    private static bool AiPartnersShown => SimConfig.Instance.AiPartnersMenu || SimMp.AiPartnersOverride > 0;

    /// <summary>
    /// Construct + register with BaseLib, and keep an open settings page in
    /// sync when the mode changes from a hotkey or console command.
    /// Called once from MainFile.Initialize; failures there are non-fatal.
    /// </summary>
    public static void Register()
    {
        _instance = new SpireMentorModConfig();
        ModConfigRegistry.Register(MainFile.ModId, _instance);

        SimRuntime.Changed += () =>
        {
            SpireMentorModConfig? cfg = _instance;
            if (cfg == null)
            {
                return;
            }
            // May fire on any thread; control refreshes touch the scene tree.
            Callable.From(cfg.ConfigReloaded).CallDeferred();
        };
        ApplyConfOverrides();
    }

    /// <summary>SpireMentor.conf's multiplayer view keys, when set, win over the
    /// saved settings (BaseLib has loaded those by now).</summary>
    private static void ApplyConfOverrides()
    {
        SimConfig c = SimConfig.Instance;
        if (c.MpAdviceView is string withAi)
        {
            MpAdviceViewWithAi = withAi;
        }
        if (c.MpAdviceViewHumans is string humans)
        {
            MpAdviceViewHumans = humans;
        }
        if (c.MpPartnerHistoryN is int n)
        {
            MpPartnerHistoryN = Math.Clamp(n, 0, PartnerIntentBoard.HistoryCap);
        }
    }

    /// <summary>The AI teammate history length slider (multiplayer view itself
    /// lives directly in the Spire Mentor toolbar popover under Mode F8).</summary>
    private void AddAdviceViewRows(Control container, Action<Control, string, string> addSlider)
    {
        addSlider(container, L10n.T("AI teammate actions listed"), nameof(MpPartnerHistoryN));
    }

    public override void SetupConfigUI(Control optionContainer)
    {
        optionContainer.AddChild(CreateSectionHeader(L10n.T("Spire Mentor AI"), alignToTop: true));
        // The page opens on a mod that, by design, is doing nothing yet. Say
        // what turning it on gets you before offering the switch.
        AddNote(optionContainer,
            L10n.T("The AI coach has two styles. Hints shows its opinion while you decide: a score on\neach card, a ranked list of moves, a win-chance bar and the route it likes on the\nmap. Coach shows nothing before you act -- press F5 to peek at its next pick -- and\nafterwards a small note says where your turn or choice differed from its own.\nF8 turns it on / off; the Spire Mentor badge's Mode switch picks the style.\nIt switches on when the game starts (untick\nthat below if you would rather press F8), and it never plays for you unless you\nask it to (F7)."));
        AddRow(optionContainer, L10n.T("Advisor mode (AI coach)"), nameof(AdvisorMode), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Turn the coach on when the game starts"), nameof(CoachOnAtLaunch), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Start in Coach style (untick: Hints)"), nameof(StartInCoachStyle), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Coach: also mark good turns with ✓"), nameof(CoachShowGoodTurns), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Game speed"), nameof(GameSpeed), CreateRawSliderControl);

        optionContainer.AddChild(CreateSectionHeader(L10n.T("HUD")));
        AddRow(optionContainer, L10n.T("Show HUD"), nameof(ShowHud), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Show ranked moves"), nameof(ShowRankedList), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Highlight the moves to make"), nameof(ShowCardLabels), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Show engine numbers (scores, eval)"), nameof(ShowNumbers), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Show map markers + route"), nameof(ShowMapMarkers), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Show win chance bar"), nameof(ShowWinBar), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Reduce combat effects"), nameof(ReduceEffects), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Panels in their own window, around the game"), nameof(PanelsInOwnWindowLive), CreateRawTickboxControl);

        if (AiPartnersShown)
        {
            optionContainer.AddChild(CreateSectionHeader(L10n.T("Co-op AI partners (experimental)")));
            AddNote(optionContainer,
                L10n.T("An AI teammate plays its own seat during the same turn as you. By default it\nstarts as soon as its board is ready; these make it let you go first. When its\nbest move needs your setup (Vulnerable, block), it holds it for you up to the\ntime below. Shift+F6 or the Partner go button makes it play now.\nClick an AI partner in the lobby to change its character."));
            AddRow(optionContainer, L10n.T("AI partner waits for your first play"), nameof(AiPartnerWaitForFirstPlay), CreateRawTickboxControl);
            AddRow(optionContainer, L10n.T("AI partner waits until you end your turn"), nameof(AiPartnerWaitForEndTurn), CreateRawTickboxControl);
            AddRow(optionContainer, L10n.T("AI partner holds for your setup play"), nameof(AiPartnerSetupHoldSeconds), CreateRawSliderControl);
        }

        if (SimConfig.Instance.MpM1Enabled)
        {
            optionContainer.AddChild(CreateSectionHeader(L10n.T("Multiplayer advice view")));
            AddAdviceViewRows(optionContainer, (c, text, prop) => AddRow(c, text, prop, CreateRawSliderControl));
        }

        optionContainer.AddChild(CreateSectionHeader(L10n.T("Advisor backend")));
        AddRow(optionContainer, L10n.T("Auto-launch Python advisor"), nameof(AdvisorAutoLaunch), CreateRawTickboxControl);
        AddRow(optionContainer, L10n.T("Advisor command (blank = default)"), nameof(AdvisorCommand), CreateRawLineEditControl);

        // BaseLib disables this whole page during a run, so the keys are the
        // only mid-run control there is -- and they were documented nowhere a
        // player would look. F1 shows the same list in-game.
        optionContainer.AddChild(CreateSectionHeader(L10n.T("Keys (press F1 in game for this list)")));
        AddNote(optionContainer,
            L10n.T("F8   AI on / off (from autopilot: take the controls back)\nF5   Coach style: peek at the AI's next pick\nF6   let the AI take just this one decision\nShift+F6   co-op: a waiting AI partner plays its turn now\nF7   let the AI keep playing until you stop it\nShift+F7   autobattle: the AI fights, you make the run's decisions\nF4   show / hide the HUD          Ctrl+L action log\nF9 / F10   game speed down / up (1x-8x)   F1   help\nCtrl+H   hide / show all the mod's panels\nCtrl+Shift+B   report a bug (asks for a note, sends only on Send)"));

        AddRestoreDefaultsButton(optionContainer);
        SetupFocusNeighbors(optionContainer);
    }

    // ------------------------------------------------------------------
    // Mid-run settings panel (SimSettingsPanel)
    // ------------------------------------------------------------------

    /// <summary>
    /// Build the mid-run panel's rows into <paramref name="container"/>
    /// (everyday settings) and <paramref name="advanced"/> (advisor and
    /// workbench plumbing most players never touch), using the same NConfig*
    /// controls as the main-menu page (they bind the static properties and
    /// self-refresh on ConfigReloaded, so every surface stays in sync).
    /// Returns false if the control factory failed -- the caller renders a
    /// pointer to the main-menu page instead.
    /// </summary>
    internal static bool BuildLiveRowsInto(Control container, Control advanced)
    {
        SpireMentorModConfig? cfg = _instance;
        if (cfg == null)
        {
            return false;
        }
        try
        {
            cfg.AddLiveRow(container, L10n.T("AI coach (advisor mode)"), nameof(AdvisorMode), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Coach on when the game starts"), nameof(CoachOnAtLaunch), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Start in Coach style (untick: Hints)"), nameof(StartInCoachStyle), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Coach: also mark good turns with ✓"), nameof(CoachShowGoodTurns), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Game speed"), nameof(GameSpeed), cfg.CreateRawSliderControl);
            cfg.AddLiveRow(container, L10n.T("Show HUD"), nameof(ShowHud), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Show ranked moves"), nameof(ShowRankedList), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Highlight the moves to make"), nameof(ShowCardLabels), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Show engine numbers (scores, eval)"), nameof(ShowNumbers), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Show map markers + route"), nameof(ShowMapMarkers), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Show win chance bar"), nameof(ShowWinBar), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Reduce combat effects"), nameof(ReduceEffects), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(container, L10n.T("Panels in their own window, around the game"), nameof(PanelsInOwnWindowLive), cfg.CreateRawTickboxControl);
            if (AiPartnersShown)
            {
                cfg.AddLiveRow(container, L10n.T("AI partner waits for your first play"), nameof(AiPartnerWaitForFirstPlay), cfg.CreateRawTickboxControl);
                cfg.AddLiveRow(container, L10n.T("AI partner waits until you end your turn"), nameof(AiPartnerWaitForEndTurn), cfg.CreateRawTickboxControl);
                cfg.AddLiveRow(container, L10n.T("AI partner holds for your setup play"), nameof(AiPartnerSetupHoldSeconds), cfg.CreateRawSliderControl);
            }
            if (SimConfig.Instance.MpM1Enabled)
            {
                cfg.AddAdviceViewRows(container, (c, text, prop) => cfg.AddLiveRow(c, text, prop, cfg.CreateRawSliderControl));
            }
            cfg.AddLiveRow(advanced, L10n.T("Auto-launch Python advisor"), nameof(AdvisorAutoLaunch), cfg.CreateRawTickboxControl);
            cfg.AddLiveRow(advanced, L10n.T("Advisor command (blank = default)"), nameof(AdvisorCommand), cfg.CreateRawLineEditControl);
            cfg.AddLiveRow(advanced, L10n.T("Workbench URL (blank = default)"), nameof(WorkbenchUrl), cfg.CreateRawLineEditControl);
            cfg.AddLiveRow(advanced, L10n.T("Browser workbench origin (blank = off)"), nameof(BrowserWorkbenchOrigin), cfg.CreateRawLineEditControl);
            cfg.AddLiveRow(advanced, L10n.T("Bug report site (blank = default)"), nameof(BugReportSite), cfg.CreateRawLineEditControl);
            return true;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SpireMentorModConfig] BuildLiveRowsInto failed: {ex.Message}");
            return false;
        }
    }

    /// <summary>A line of explanation under a mid-run row.</summary>
    private void AddLiveNote(Control container, string text)
    {
        MegaRichTextLabel label = CreateRawLabelControl(text, 15);
        label.FitContent = true;
        label.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        container.AddChild(label);
    }

    private void AddLiveRow(Control container, string labelText, string propertyName,
        Func<PropertyInfo, Control> controlCreator)
    {
        PropertyInfo property = typeof(SpireMentorModConfig).GetProperty(propertyName)
            ?? throw new InvalidOperationException($"No such config property: {propertyName}");
        Control control = controlCreator(property);
        var row = new HBoxContainer();
        row.AddThemeConstantOverride("separation", 8);
        MegaRichTextLabel label = CreateRawLabelControl(labelText, 18);
        label.FitContent = true;
        label.CustomMinimumSize = new Godot.Vector2(280f, 0f);
        label.SizeFlagsVertical = Control.SizeFlags.ShrinkCenter;
        row.AddChild(label);
        row.AddChild(control);
        container.AddChild(row);
    }

    private static bool _livePersistHooked;

    /// <summary>
    /// BaseLib only saves configs on settings-submenu close and on quit; the
    /// toolbar and the mid-run panel edit outside that flow, so hook every
    /// change into a debounced save. Idempotent.
    /// </summary>
    internal static void EnsureLivePersistHook()
    {
        SpireMentorModConfig? cfg = _instance;
        if (cfg == null || _livePersistHooked)
        {
            return;
        }
        _livePersistHooked = true;
        cfg.ConfigChanged += (_, _) => cfg.SaveDebounced();
    }

    /// <summary>
    /// A row of explanatory text with no control attached -- the page has to
    /// carry its own documentation, since SpireMentor ships no .pck and so has
    /// no loc table for tooltips.
    /// </summary>
    private void AddNote(Control container, string text)
    {
        MegaRichTextLabel label = CreateRawLabelControl(text, 20);
        // The helper builds rows for NConfigOptionRow, which sizes its label
        // for it; standing on its own in the VBox a multi-line label would
        // collapse to zero height, so it has to size to its own content.
        label.FitContent = true;
        label.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        container.AddChild(label);
        container.AddChild(CreateDividerControl());
    }

    /// <summary>
    /// CreateStandardOption with explicit label text instead of the
    /// loc-or-property-name fallback.
    /// </summary>
    private void AddRow(Control container, string labelText, string propertyName,
        Func<PropertyInfo, Control> controlCreator)
    {
        PropertyInfo property = typeof(SpireMentorModConfig).GetProperty(propertyName)
            ?? throw new InvalidOperationException($"No such config property: {propertyName}");
        Control control = controlCreator(property);
        Control label = CreateRawLabelControl(labelText, 28);
        var row = new NConfigOptionRow(ModPrefix, property.Name, label, control);
        control.ClearFocusNeighbors();
        container.AddChild(row);
        container.AddChild(CreateDividerControl());
    }
}
