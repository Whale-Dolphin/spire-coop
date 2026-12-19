// MpTeamView.cs -- shared multiplayer HUD state (replaces the separate right-side
// SimPartnerIntentPanel): holds the single PartnerIntentBoard fed by
// PartnerBrainController / SimMpM1Advisor, and the live multiplayer view choice
// ("AI only" / "AI + me" / "everyone" or "my view" / "everyone") controlled from
// the Spire Mentor toolbar popover.

using System;
using System.Linq;
using MegaCrit.Sts2.Core.Runs;

namespace SpireMentor;

internal static class MpTeamView
{
    /// <summary>Per-seat AI intents + global team ranking; written on main thread.</summary>
    public static readonly PartnerIntentBoard Board = new();

    /// <summary>True when a multiplayer run (2+ seats) is currently active.</summary>
    public static bool IsMultiplayer =>
        RunManager.Instance?.DebugOnlyGetState()?.Players.Count > 1;

    /// <summary>True when the run has an AI teammate: one this game hosts, or (a co-op
    /// friend) one the host's snapshots describe.</summary>
    public static bool HasAiPartners =>
        SimAiPartner.All.Count > 0 || Board.Seats.Any() || Board.TeamMoves.Any(m => m.IsAi);

    /// <summary>The saved view for a run with (or without) AI teammates.</summary>
    public static MpAdviceView SavedView(bool hasAi) => MpAdviceViews.Effective(
        SpireMentorModConfig.MpAdviceViewWithAi, SpireMentorModConfig.MpAdviceViewHumans, hasAi);

    /// <summary>The active view of the run in progress; Me in solo runs.</summary>
    public static MpAdviceView CurrentView => IsMultiplayer ? SavedView(HasAiPartners) : MpAdviceView.Me;

    /// <summary>How many recent actions per AI teammate to display (0 = hidden).</summary>
    public static int HistoryN =>
        (int)Math.Clamp(Math.Round(SpireMentorModConfig.MpPartnerHistoryN), 0, PartnerIntentBoard.HistoryCap);

    /// <summary>Switch the multiplayer view from the toolbar. If the mod is currently
    /// Off, turns on Hints so the chosen panels appear immediately.</summary>
    public static void SelectView(bool hasAi, MpAdviceView view, bool autoEnableIfOff = true)
    {
        if (hasAi)
        {
            SpireMentorModConfig.MpAdviceViewWithAi = MpAdviceViews.Key(view);
        }
        else
        {
            SpireMentorModConfig.MpAdviceViewHumans = MpAdviceViews.Key(view);
        }
        SpireMentorModConfig.SaveSoon();
        if (autoEnableIfOff && SimRuntime.Mode == SimMode.Off)
        {
            SimRuntime.SetModeAndStyle(SimMode.Advisor, AdviceStyle.Hints);
        }
        else
        {
            SimRuntime.NotifyChanged();
        }
        SimActionLog.Note(L10n.F("Advice view: {0}", MpAdviceViews.Describe(view)));
    }
}
