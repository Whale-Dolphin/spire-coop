// SimMode.cs -- runtime operating mode + live settings layer.
//
// SimConfig (SpireMentor.conf) stays the authoritative, immutable, file-based
// configuration: the parity/win-rate sweep lane drives the mod purely through
// that file and must keep behaving identically. SimRuntime sits on top of it
// as the LIVE state -- initialised from the file at startup, mutable
// afterwards (BaseLib settings page, hotkeys, console commands), with a
// Changed event for the HUD/advisor to react to.
//
// Mode semantics:
//   Off       -- the mod is inert beyond the TCP server: no Harmony behavior
//                changes, no HUD, the game plays 100% vanilla.
//   Advisor   -- the HUMAN plays; the mod observes decision points, asks the
//                Python advisor for a ranking, and renders it -- before the
//                player acts in the Hints style, only on F5 / afterwards (the
//                coach chip) in the Coach style (SimRuntime.Style). Must never
//                enable NonInteractiveMode/AutoSlay paths: with
//                AutoSlayerCheck active, Cmd.ScaledWait skips all waits and
//                CombatManager.Pause() no-ops -- unplayable for a human.
//
// The mod starts in Off. A human launch then flips Off -> Advisor once the
// game is up if the persisted CoachOnAtLaunch setting allows it
// (MainFile.CoachOnWhenReadyAsync).

using System;
using System.Threading;

namespace SpireMentor;

public enum SimMode
{
    Off,
    Advisor,
}

public static class SimRuntime
{
    /// <summary>
    /// Raised after any SimRuntime property changes. May fire on ANY thread
    /// (settings UI = main thread, bridge/console = worker threads);
    /// subscribers that touch the scene tree must marshal via CallDeferred.
    /// </summary>
    public static event Action? Changed;

    private static int _mode; // int-backed for Interlocked; values are SimMode

    /// <summary>
    /// The live operating mode; every hook reads it on each call, so a flip
    /// takes effect immediately without re/un-patching.
    /// </summary>
    public static SimMode Mode
    {
        get => (SimMode)Volatile.Read(ref _mode);
        set
        {
            if (Interlocked.Exchange(ref _mode, (int)value) == (int)value)
            {
                return;
            }
            RaiseChanged();
        }
    }

    private static int _style = (int)AdviceStyle.Coach; // values are AdviceStyle

    /// <summary>
    /// The advice style inside Advisor mode (CoachStyle.cs): Hints renders
    /// the AI's opinion before the player acts, Coach renders nothing until
    /// they have (F5 peeks). The advisor computes advice either way, so F6/F7
    /// and the unattended drivers -- which read SimAdvisor's standing
    /// recommendation, never the HUD -- work the same in both.
    /// </summary>
    public static AdviceStyle Style
    {
        get => (AdviceStyle)Volatile.Read(ref _style);
        set
        {
            if (Interlocked.Exchange(ref _style, (int)value) == (int)value)
            {
                return;
            }
            RaiseChanged();
        }
    }

    /// <summary>Advisor mode in the Coach style: every pre-action advice
    /// surface (panel, eval bar, line, card scores, map markers, toolbar
    /// note) stays empty.</summary>
    public static bool CoachStyleActive => Mode == SimMode.Advisor && Style == AdviceStyle.Coach;

    /// <summary>Set mode and style together, raising Changed at most once
    /// per actual change.</summary>
    public static void SetModeAndStyle(SimMode mode, AdviceStyle style)
    {
        // Style first: the mode flip is what subscribers react to, and it
        // must already see the style it lands in.
        bool styleChanged = Interlocked.Exchange(ref _style, (int)style) != (int)style;
        bool modeChanged = Interlocked.Exchange(ref _mode, (int)mode) != (int)mode;
        if (styleChanged || modeChanged)
        {
            RaiseChanged();
        }
    }

    private static int _advisorAutoplayArmed; // int-backed bool for Volatile

    /// <summary>
    /// True while advisor-mode autoplay (F7) is armed. Written by SimAdvisor
    /// on every arm/disarm so the speed patches below can consult it without
    /// reaching into SimAdvisor's private state.
    /// </summary>
    public static bool AdvisorAutoplayArmed
    {
        get => Volatile.Read(ref _advisorAutoplayArmed) != 0;
        set => Volatile.Write(ref _advisorAutoplayArmed, value ? 1 : 0);
    }

    /// <summary>
    /// One-time startup initialisation from the config file. Sets fields
    /// directly (no Changed event -- nothing is subscribed yet, and startup
    /// must not look like a user action).
    /// </summary>
    public static void InitializeFrom(SimConfig config)
    {
        _mode = (int)SimMode.Off;
        // The persisted default style (settings: "start in Coach style"). The
        // launch path re-reads it once BaseLib has loaded the saved value
        // (MainFile.CoachOnWhenReadyAsync).
        // Guarded: the settings class derives from a BaseLib type, and a
        // missing BaseLib must not take the boot down with it.
        try
        {
            _style = (int)ReadDefaultStyle();
        }
        catch (Exception)
        {
            _style = (int)CoachStyle.FromDefaultFlag(CoachStyle.CoachByDefault);
        }
    }

    /// <summary>Separate and never inlined, so a BaseLib type-load failure
    /// surfaces inside the caller's try instead of at its JIT.</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static AdviceStyle ReadDefaultStyle() => SpireMentorModConfig.DefaultAdviceStyle;

    /// <summary>
    /// Raise Changed for live state that lives outside SimRuntime (e.g. a
    /// hotkey flipped a HUD toggle on SpireMentorModConfig) so the HUD and an
    /// open settings page refresh.
    /// </summary>
    public static void NotifyChanged() => RaiseChanged();

    private static void RaiseChanged()
    {
        try
        {
            Changed?.Invoke();
        }
        catch (Exception ex)
        {
            Godot.GD.PrintErr($"[SpireMentor] SimRuntime.Changed handler threw: {ex}");
        }
    }
}
