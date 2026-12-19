// PartnerIntent.cs -- what each AI teammate wants to do next, for the HUD's
// "AI teammates" panel (SimPartnerIntentPanel): ranking a DECISION_REPLY's
// probabilities, the per-seat intent / history state, and the panel's words.
//
// Data flow: PartnerBrainController (main thread) turns every applied partner
// reply into labelled IntentOptions and feeds PartnerIntentBoard; the panel's
// ticker renders PartnerIntentText.Build(board, ...) from that cache only --
// it never asks the server anything, so gameplay timing is untouched.
//
// Reply semantics (spire_coop/mod_bridge backend.py, global_backend.py):
//   * seat-filtered frame (M1 backends): `probs` is one softmax over this
//     seat's rows, plus a trailing WAIT slot when allow_wait -- a real
//     probability, so the WAIT row is ranked with the rest.
//   * global action table (team_global_b2/1): `probs` is one softmax over
//     EVERY seat's rows (rowSeats names each row's owner); the trailing slot
//     only repeats the team-best probability. The seat's own rows are shown
//     renormalised ("if this seat acts, which move"), the trailing slot is
//     ignored, and the team-wide argmax is the "team best".
//
// Game-free on purpose (no Godot, no sts2.dll) so tests/unit can link it.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace SpireMentor;

/// <summary>One reply row: its index in the SPOB action table (-1 for WAIT),
/// and the probability shown for it.</summary>
internal readonly record struct IntentRow(int Row, double Prob, bool IsWait);

/// <summary>The team-wide argmax row of a global reply and its owner seat.</summary>
internal readonly record struct TeamBestRow(int Row, int Seat, double Prob);

internal static class PartnerIntentRanking
{
    /// <summary>
    /// The seat's own rows, best first (ties keep row order). <paramref name="nRows"/>
    /// is the action-table size; <paramref name="rowSeats"/> is null for a
    /// seat-filtered frame (every row is the seat's own, WAIT slot ranked),
    /// else the owner of each row (own rows keep their team-wide probability so they compare
    /// directly with the awaited teammate's move; WAIT slot ignored).
    /// Rows with zero probability (masked) are dropped.
    /// </summary>
    public static List<IntentRow> OwnRows(IReadOnlyList<double> probs, int nRows, IReadOnlyList<int>? rowSeats, int seat)
    {
        var rows = new List<IntentRow>();
        int n = Math.Min(nRows, probs.Count);
        for (int r = 0; r < n; r++)
        {
            if (rowSeats != null && (r >= rowSeats.Count || rowSeats[r] != seat))
            {
                continue;
            }
            rows.Add(new IntentRow(r, probs[r], false));
        }
        if (rowSeats == null && probs.Count > nRows)
        {
            rows.Add(new IntentRow(-1, probs[nRows], true));
        }
        rows.RemoveAll(x => !(x.Prob > 0));
        // List.Sort is unstable: order by (prob desc, row asc), WAIT (-1) last on ties.
        rows.Sort((a, b) =>
        {
            int c = b.Prob.CompareTo(a.Prob);
            return c != 0 ? c : (a.IsWait ? int.MaxValue : a.Row).CompareTo(b.IsWait ? int.MaxValue : b.Row);
        });
        return rows;
    }

    /// <summary>Per seat, its rows best first with their raw (team-wide)
    /// probabilities, from a global reply. Empty without rowSeats.</summary>
    public static SortedDictionary<int, List<IntentRow>> RowsBySeat(IReadOnlyList<double> probs, int nRows, IReadOnlyList<int>? rowSeats)
    {
        var bySeat = new SortedDictionary<int, List<IntentRow>>();
        if (rowSeats == null)
        {
            return bySeat;
        }
        int n = Math.Min(Math.Min(nRows, probs.Count), rowSeats.Count);
        for (int r = 0; r < n; r++)
        {
            if (!(probs[r] > 0))
            {
                continue;
            }
            if (!bySeat.TryGetValue(rowSeats[r], out List<IntentRow>? rows))
            {
                rows = new List<IntentRow>();
                bySeat[rowSeats[r]] = rows;
            }
            rows.Add(new IntentRow(r, probs[r], false));
        }
        foreach (List<IntentRow> rows in bySeat.Values)
        {
            rows.Sort((x, y) => y.Prob != x.Prob ? y.Prob.CompareTo(x.Prob) : x.Row.CompareTo(y.Row));
        }
        return bySeat;
    }

    /// <summary>The HUD mark of a dispatched action: the server's coop-assist
    /// override (assist.changed / assist.override) wins over the watchdog.</summary>
    public static PartnerActionMark MarkFor(bool assistChanged, string? assistReason, bool afterWatchdog)
    {
        if (assistChanged && assistReason != null)
        {
            if (assistReason.StartsWith("follow", StringComparison.Ordinal))
            {
                return PartnerActionMark.FollowsVote;
            }
            if (assistReason.StartsWith("avoid", StringComparison.Ordinal))
            {
                return PartnerActionMark.AvoidsRelic;
            }
        }
        return afterWatchdog ? PartnerActionMark.Watchdog : PartnerActionMark.None;
    }

    /// <summary>Every legal row across all seats of a global reply, best first
    /// (ties keep row order), with raw team-wide probabilities. Empty without rowSeats.</summary>
    public static List<TeamBestRow> TeamAllRows(IReadOnlyList<double> probs, int nRows, IReadOnlyList<int>? rowSeats)
    {
        var rows = new List<TeamBestRow>();
        if (rowSeats == null)
        {
            return rows;
        }
        int n = Math.Min(Math.Min(nRows, probs.Count), rowSeats.Count);
        for (int r = 0; r < n; r++)
        {
            if (probs[r] > 0)
            {
                rows.Add(new TeamBestRow(r, rowSeats[r], probs[r]));
            }
        }
        rows.Sort((a, b) => b.Prob != a.Prob ? b.Prob.CompareTo(a.Prob) : a.Row.CompareTo(b.Row));
        return rows;
    }

    /// <summary>The first highest-probability row of a global reply, with its
    /// owner seat (raw team-wide probability). Null without rowSeats.</summary>
    public static TeamBestRow? TeamBest(IReadOnlyList<double> probs, int nRows, IReadOnlyList<int>? rowSeats)
    {
        if (rowSeats == null)
        {
            return null;
        }
        int n = Math.Min(Math.Min(nRows, probs.Count), rowSeats.Count);
        int best = -1;
        for (int r = 0; r < n; r++)
        {
            if (best < 0 || probs[r] > probs[best])
            {
                best = r;
            }
        }
        return best < 0 ? null : new TeamBestRow(best, rowSeats[best], probs[best]);
    }
}

/// <summary>A labelled option of an AI teammate's decision. <paramref name="IsWait"/>
/// marks the "wait for X to play" action row (still carries a real probability bar).</summary>
internal sealed record IntentOption(string Label, double Prob, bool IsWait = false);

/// <summary>One ranked action across the whole team in the unified Global view.</summary>
internal sealed record TeamRankedMove(int Seat, string SeatName, bool IsLocal, bool IsAi, string Label, double Prob);

/// <summary>Why a dispatched action was not the model's own free pick.</summary>
internal enum PartnerActionMark
{
    None,
    /// <summary>The server's coop assist moved the vote onto the humans' map node / event option.</summary>
    FollowsVote,
    /// <summary>The server's coop assist avoided a relic someone else claimed.</summary>
    AvoidsRelic,
    /// <summary>Picked right after the wait watchdog stopped a WAIT that outlived its limit.</summary>
    Watchdog,
}

/// <summary>One action an AI teammate actually dispatched. <paramref name="Turn"/>
/// is the combat round (-1 out of combat).</summary>
internal sealed record PartnerHistoryEntry(string Label, double Prob, int Turn, PartnerActionMark Mark);

internal enum PartnerIntentStatus
{
    /// <summary>No current decision (between turns, enemy turn, stale).</summary>
    Idle,
    Thinking,
    /// <summary>The model chose WAIT.</summary>
    Waiting,
    /// <summary>The mod holds the seat (pace setting, human-first vote).</summary>
    Held,
    Acted,
}

internal enum PartnerHold
{
    FirstPlay,
    EndTurn,
    HumanVotes,
}

/// <summary>One AI teammate's latest decision, as the board keeps it.</summary>
internal sealed class PartnerSeatIntent
{
    public string Name = "";
    public PartnerIntentStatus Status = PartnerIntentStatus.Idle;
    /// <summary>The status before the current Thinking began (shown while the
    /// query is younger than <see cref="PartnerIntentBoard.ThinkingShowAfter"/>).</summary>
    public PartnerIntentStatus PrevStatus = PartnerIntentStatus.Idle;
    public double ThinkingSince;
    public double UpdatedAt;
    /// <summary>Top options of the latest reply (kept through the next Thinking).</summary>
    public List<IntentOption> Options = new();
    public string? WaitForName;
    /// <summary>The seat a WAIT waits on and that seat's awaited move ("Bash → Nibbit").</summary>
    public int? WaitForSeat;
    public string? WaitForMove;
    /// <summary>Co-op friend: the human players the AI waits on to vote (from the host).</summary>
    public string? WaitingVoters;
    /// <summary>Co-op friend: the host's "Recent: ..." line (this board has no history of its own).</summary>
    public string? RemoteHistoryLine;
    public PartnerHold Hold;
    public PartnerHistoryEntry? Acted;
    /// <summary>Oldest first, capped at <see cref="PartnerIntentBoard.HistoryCap"/>.</summary>
    public readonly List<PartnerHistoryEntry> History = new();
}

/// <summary>A human teammate's moves as the shared global model ranks them
/// (top rows, raw team-wide probabilities), from the latest global reply.</summary>
internal sealed record HumanSuggestion(string Name, IReadOnlyList<IntentOption> Options, ulong Epoch);

/// <summary>The team-best line's data (global backends only).</summary>
internal sealed record TeamBestIntent(string SeatName, string Label, double Prob, ulong Epoch);

/// <summary>
/// Per-seat cache of the AI teammates' latest replies. Main thread only
/// (PartnerBrainController writes, the panel's ticker reads). Staleness:
/// a new turn clears every intent and the team best; combat start / end also
/// clears the history ("this combat" / "since the fight"); out of combat an
/// intent older than <see cref="OutOfCombatStaleSeconds"/> reads as idle.
/// </summary>
internal sealed class PartnerIntentBoard
{
    public const int HistoryCap = 20;
    public const int TopK = 3;
    public const int TeamTopK = 8;
    public const double OutOfCombatStaleSeconds = 30.0;
    /// <summary>A query this young keeps showing the previous status: replies
    /// land in ~50-100 ms, and "thinking…" flashing every action is noise.</summary>
    public const double ThinkingShowAfter = 0.3;

    private readonly SortedDictionary<int, PartnerSeatIntent> _seats = new();
    private readonly SortedDictionary<int, HumanSuggestion> _humans = new();

    public bool InCombat { get; private set; }
    /// <summary>WaitCoordinator.BoardEpoch as of the controller's last tick.</summary>
    public ulong Epoch { get; private set; }
    /// <summary>The server scores the whole team (HELLO_ACK global_actions).</summary>
    public bool GlobalSupported { get; private set; }
    public TeamBestIntent? TeamBest { get; private set; }
    public IReadOnlyList<TeamRankedMove> TeamMoves { get; private set; } = Array.Empty<TeamRankedMove>();
    public ulong TeamMovesEpoch { get; private set; }

    public IEnumerable<KeyValuePair<int, PartnerSeatIntent>> Seats => _seats;

    public IEnumerable<KeyValuePair<int, HumanSuggestion>> Humans => _humans;

    public bool IsCurrent(HumanSuggestion h) => h.Epoch == Epoch;

    public PartnerSeatIntent? Seat(int seat) => _seats.TryGetValue(seat, out PartnerSeatIntent? s) ? s : null;

    public bool IsTeamBestCurrent => TeamBest != null && TeamBest.Epoch == Epoch;

    public bool IsTeamMovesCurrent => TeamMoves.Count > 0 && TeamMovesEpoch == Epoch;

    public void Reset()
    {
        _seats.Clear();
        _humans.Clear();
        TeamBest = null;
        TeamMoves = Array.Empty<TeamRankedMove>();
        TeamMovesEpoch = 0;
        InCombat = false;
    }

    public void OnTick(ulong epoch, bool globalSupported)
    {
        Epoch = epoch;
        GlobalSupported = globalSupported;
    }

    public void OnQuerySent(int seat, string name, double now)
    {
        PartnerSeatIntent s = Get(seat, name);
        if (s.Status != PartnerIntentStatus.Thinking)
        {
            s.PrevStatus = s.Status;
            s.ThinkingSince = now;
        }
        s.Status = PartnerIntentStatus.Thinking;
    }

    /// <summary>The query failed or its reply was dropped: back to what it showed.</summary>
    public void OnQueryDropped(int seat)
    {
        if (Seat(seat) is { Status: PartnerIntentStatus.Thinking } s)
        {
            s.Status = s.PrevStatus;
        }
    }

    public void OnHeld(int seat, string name, PartnerHold hold, double now)
    {
        PartnerSeatIntent s = Get(seat, name);
        if (s.Status != PartnerIntentStatus.Held || s.Hold != hold)
        {
            s.UpdatedAt = now;
        }
        s.Status = PartnerIntentStatus.Held;
        s.Hold = hold;
    }

    public void OnWait(int seat, IReadOnlyList<IntentOption> options, string? waitForName, double now,
        int? waitForSeat = null, string? waitForMove = null)
    {
        PartnerSeatIntent s = Get(seat, null);
        s.Status = PartnerIntentStatus.Waiting;
        int cap = options.Count > 0 && options[0].IsWait ? TopK + 1 : TopK;
        s.Options = options.Take(cap).ToList();
        s.WaitForName = waitForName;
        s.WaitForSeat = waitForSeat;
        s.WaitForMove = waitForMove;
        s.UpdatedAt = now;
    }

    public void OnActed(int seat, IReadOnlyList<IntentOption> options, PartnerHistoryEntry chosen, double now)
    {
        PartnerSeatIntent s = Get(seat, null);
        s.Status = PartnerIntentStatus.Acted;
        s.Options = options.Take(TopK).ToList();
        s.WaitForName = null;
        s.WaitForSeat = null;
        s.WaitForMove = null;
        s.Acted = chosen;
        s.UpdatedAt = now;
        s.History.Add(chosen);
        if (s.History.Count > HistoryCap)
        {
            s.History.RemoveRange(0, s.History.Count - HistoryCap);
        }
    }

    public void OnTeamBest(TeamBestIntent teamBest) => TeamBest = teamBest;

    /// <summary>Co-op friend: one AI teammate as the host's snapshot describes it.</summary>
    public void OnRemotePartnerSnapshot(
        int seat,
        string name,
        PartnerIntentStatus status,
        PartnerHold hold,
        IReadOnlyList<IntentOption> options,
        string? waitForName,
        int? waitForSeat,
        string? waitForMove,
        string? historyLine,
        string? waitingVoters,
        double now)
    {
        PartnerSeatIntent s = Get(seat, name);
        s.Status = status;
        s.Hold = hold;
        int cap = options.Count > 0 && options[0].IsWait ? TopK + 1 : TopK;
        s.Options = options.Take(cap).ToList();
        s.WaitForName = waitForName;
        s.WaitForSeat = waitForSeat;
        s.WaitForMove = waitForMove;
        s.RemoteHistoryLine = historyLine;
        s.WaitingVoters = status == PartnerIntentStatus.Held && hold == PartnerHold.HumanVotes ? waitingVoters : null;
        s.UpdatedAt = now;
    }

    public void OnTeamMoves(IReadOnlyList<TeamRankedMove> moves, ulong epoch)
    {
        TeamMoves = moves.Take(TeamTopK).ToList();
        TeamMovesEpoch = epoch;
    }

    public void OnHumanSuggestion(int seat, HumanSuggestion suggestion) =>
        _humans[seat] = suggestion with { Options = suggestion.Options.Take(TopK).ToList() };

    public void OnTurnStarted()
    {
        foreach (PartnerSeatIntent s in _seats.Values)
        {
            ClearIntent(s);
        }
        TeamBest = null;
        TeamMoves = Array.Empty<TeamRankedMove>();
        TeamMovesEpoch = 0;
        _humans.Clear();
    }

    public void OnCombatStarted() => OnCombatBoundary(true);

    public void OnCombatEnded() => OnCombatBoundary(false);

    /// <summary>The status to show now: a young Thinking shows the previous
    /// one, an old out-of-combat intent reads as idle.</summary>
    public PartnerIntentStatus ShownStatus(PartnerSeatIntent s, double now)
    {
        PartnerIntentStatus status = s.Status == PartnerIntentStatus.Thinking && now - s.ThinkingSince < ThinkingShowAfter
            ? s.PrevStatus
            : s.Status;
        if (!InCombat && status is PartnerIntentStatus.Acted or PartnerIntentStatus.Waiting
            && now - s.UpdatedAt > OutOfCombatStaleSeconds)
        {
            return PartnerIntentStatus.Idle;
        }
        return status;
    }

    private void OnCombatBoundary(bool inCombat)
    {
        InCombat = inCombat;
        foreach (PartnerSeatIntent s in _seats.Values)
        {
            ClearIntent(s);
            s.History.Clear();
        }
        TeamBest = null;
        TeamMoves = Array.Empty<TeamRankedMove>();
        TeamMovesEpoch = 0;
        _humans.Clear();
    }

    private static void ClearIntent(PartnerSeatIntent s)
    {
        // An in-flight query stays "thinking"; its reply re-fills the rest.
        if (s.Status != PartnerIntentStatus.Thinking)
        {
            s.Status = PartnerIntentStatus.Idle;
        }
        s.PrevStatus = PartnerIntentStatus.Idle;
        s.Options.Clear();
        s.WaitForName = null;
        s.WaitForSeat = null;
        s.WaitForMove = null;
        s.WaitingVoters = null;
        s.Acted = null;
    }

    private PartnerSeatIntent Get(int seat, string? name)
    {
        if (!_seats.TryGetValue(seat, out PartnerSeatIntent? s))
        {
            s = new PartnerSeatIntent();
            _seats[seat] = s;
        }
        if (!string.IsNullOrEmpty(name))
        {
            s.Name = name;
        }
        else if (s.Name.Length == 0)
        {
            s.Name = L10n.F("AI partner {0}", seat + 1);
        }
        return s;
    }
}

/// <summary>The multiplayer "Advice view". With AI teammates: Ai, AiAndMe,
/// All; an all-human co-op run: Me, All. A one-seat run never asks.</summary>
internal enum MpAdviceView
{
    /// <summary>My coach only (all-human co-op default; the old behaviour).</summary>
    Me,
    /// <summary>The AI teammates' panel only; my own coach is hidden.</summary>
    Ai,
    /// <summary>My coach and the AI teammates' panel (with-AI default).</summary>
    AiAndMe,
    /// <summary>Everyone: my coach, the AI teammates, the human teammates'
    /// moves from the shared global model, and the team's best move.</summary>
    All,
}

internal static class MpAdviceViews
{
    public const string WithAiDefault = "ai_and_me";
    public const string HumansDefault = "me";

    /// <summary>The view for this run from the two saved settings (conf words
    /// "ai" | "ai_and_me" | "all" and "me" | "all"); an unknown word is the default.</summary>
    public static MpAdviceView Effective(string? withAiSetting, string? humansSetting, bool hasAiPartners) =>
        hasAiPartners
            ? withAiSetting switch
            {
                "ai" => MpAdviceView.Ai,
                "all" => MpAdviceView.All,
                _ => MpAdviceView.AiAndMe,
            }
            : humansSetting == "all" ? MpAdviceView.All : MpAdviceView.Me;

    public static string Key(MpAdviceView v) => v switch
    {
        MpAdviceView.Ai => "ai",
        MpAdviceView.AiAndMe => "ai_and_me",
        MpAdviceView.All => "all",
        _ => "me",
    };

    private static readonly MpAdviceView[] WithAiChoices = { MpAdviceView.Ai, MpAdviceView.AiAndMe, MpAdviceView.All };
    private static readonly MpAdviceView[] HumansChoices = { MpAdviceView.Me, MpAdviceView.All };

    /// <summary>Ordered view choices shown in the toolbar for this run type.</summary>
    public static IReadOnlyList<MpAdviceView> Choices(bool hasAiPartners) =>
        hasAiPartners ? WithAiChoices : HumansChoices;

    /// <summary>The next choice valid for the run type (the hotkey / settings button).</summary>
    public static MpAdviceView Next(MpAdviceView v, bool hasAiPartners) => hasAiPartners
        ? v switch
        {
            MpAdviceView.Ai => MpAdviceView.AiAndMe,
            MpAdviceView.AiAndMe => MpAdviceView.All,
            _ => MpAdviceView.Ai,
        }
        : v == MpAdviceView.All ? MpAdviceView.Me : MpAdviceView.All;

    public static bool ShowsMyAdvice(MpAdviceView v) => v != MpAdviceView.Ai;

    public static bool ShowsPartners(MpAdviceView v) => v != MpAdviceView.Me;

    /// <summary>Human teammates' moves and the team best (and the local
    /// coach asks with the global frame).</summary>
    public static bool ShowsTeam(MpAdviceView v) => v == MpAdviceView.All;

    public static string Describe(MpAdviceView v) => v switch
    {
        MpAdviceView.Ai => L10n.T("AI only"),
        MpAdviceView.AiAndMe => L10n.T("AI + me"),
        MpAdviceView.All => L10n.T("everyone"),
        _ => L10n.T("my view"),
    };
}

/// <summary>One AI teammate's block in the panel.</summary>
internal sealed record PartnerBlockText(string Header, string Status, IReadOnlyList<IntentOption> Options, string? History);

/// <summary>The panel's content; empty when there is nothing to show.</summary>
/// <summary>A human teammate's block: the global model's moves for that seat.</summary>
internal sealed record HumanBlockText(string Header, IReadOnlyList<IntentOption> Options, bool Stale);

/// <summary>The panel's content; empty when there is nothing to show.
/// <paramref name="TeamNote"/> says why the team part is missing or partial.</summary>
internal sealed record PartnerIntentViewText(
    IReadOnlyList<PartnerBlockText> Partners,
    IReadOnlyList<HumanBlockText> Humans,
    IReadOnlyList<TeamRankedMove> TeamMoves,
    bool TeamMovesStale,
    string? TeamBest,
    bool TeamBestStale,
    string? TeamNote)
{
    public static readonly PartnerIntentViewText Empty =
        new(Array.Empty<PartnerBlockText>(), Array.Empty<HumanBlockText>(), Array.Empty<TeamRankedMove>(), false, null, false, null);

    public bool IsEmpty => Partners.Count == 0 && Humans.Count == 0 && TeamMoves.Count == 0 && TeamBest == null && TeamNote == null;
}

internal static class PartnerIntentText
{
    /// <summary>"45%", "<1%" under half a percent (the HUD's share column).</summary>
    public static string Pct(double p)
    {
        double v = Math.Clamp(p, 0.0, 1.0);
        return v < 0.005 ? "<1%" : v.ToString("0%", CultureInfo.InvariantCulture);
    }

    /// <summary>A mapper label in the panel's words: "Card -> Target" with an
    /// arrow, the mapper's fixed English verbs translated.</summary>
    public static string Label(string label)
    {
        string l = label.Replace(" -> ", " → ");
        return l switch
        {
            "End turn" => L10n.T("End turn"),
            "Skip" => L10n.T("Skip"),
            "Confirm" => L10n.T("Confirm"),
            "Proceed" => L10n.T("Proceed"),
            "Leave shop" => L10n.T("Leave shop"),
            "Open chest" => L10n.T("Open chest"),
            "Wait" => L10n.T("Wait"),
            _ => l,
        };
    }

    public static string MarkText(PartnerActionMark mark) => mark switch
    {
        PartnerActionMark.FollowsVote => L10n.T("(follows vote)"),
        PartnerActionMark.AvoidsRelic => L10n.T("(avoids relic)"),
        PartnerActionMark.Watchdog => L10n.T("(watchdog)"),
        _ => "",
    };

    /// <summary>"Bash → Nibbit 45% (follows vote)".</summary>
    public static string Entry(PartnerHistoryEntry e)
    {
        string s = $"{e.Label} {Pct(e.Prob)}";
        return e.Mark == PartnerActionMark.None ? s : $"{s} {MarkText(e.Mark)}";
    }

    /// <summary>"Recent: newest · older · ..." (at most <paramref name="n"/>), null when none.</summary>
    public static string? HistoryLine(IReadOnlyList<PartnerHistoryEntry> oldestFirst, int n)
    {
        if (n <= 0 || oldestFirst.Count == 0)
        {
            return null;
        }
        IEnumerable<string> newest = oldestFirst.Reverse().Take(n).Select(Entry);
        return L10n.F("Recent: {0}", string.Join(" · ", newest));
    }

    public static string Status(PartnerSeatIntent s, PartnerIntentStatus shown) => shown switch
    {
        PartnerIntentStatus.Thinking => L10n.T("thinking…"),
        PartnerIntentStatus.Waiting => s.WaitForName is { Length: > 0 } who
            ? s.WaitForMove is { Length: > 0 } move
                ? L10n.F("waiting for {0} to play first: {1}", who, move)
                : L10n.F("waiting for {0} to act first", who)
            : L10n.T("waiting for a teammate to act first"),
        PartnerIntentStatus.Held => s.Hold switch
        {
            PartnerHold.FirstPlay => L10n.T("waiting for your first play"),
            PartnerHold.EndTurn => L10n.T("waiting for you to end your turn"),
            _ => s.WaitingVoters is { Length: > 0 } voters
                ? L10n.F("waiting for {0} to vote", voters)
                : L10n.T("waiting for the humans to vote"),
        },
        PartnerIntentStatus.Acted when s.Acted != null => L10n.F("just played: {0}", Entry(s.Acted)),
        _ => L10n.T("not deciding"),
    };

    /// <summary>Compact one-line summary for an AI teammate at the footer of the unified Global card.</summary>
    public static string CompactPartnerSummary(PartnerBlockText b)
    {
        string head = b.Options.Count > 0 && b.Options[0].IsWait
            ? $"{b.Options[0].Label} {Pct(b.Options[0].Prob)}"
            : b.Status;
        return b.History is { Length: > 0 } h
            ? $"{b.Header}：{head} · {h}"
            : $"{b.Header}：{head}";
    }

    /// <summary>The panel's content for <paramref name="view"/>. Partner options
    /// show only with a current decision (Waiting, Acted, or Thinking right
    /// after one). The team part (whole-team ranked moves, team best) needs a
    /// global model and a combat frame; otherwise a note says so.</summary>
    public static PartnerIntentViewText Build(PartnerIntentBoard board, double now, MpAdviceView view, int historyN)
    {
        var blocks = new List<PartnerBlockText>();
        if (MpAdviceViews.ShowsPartners(view))
        {
            foreach ((int _, PartnerSeatIntent s) in board.Seats)
            {
                PartnerIntentStatus shown = board.ShownStatus(s, now);
                bool hasOptions = shown is PartnerIntentStatus.Waiting or PartnerIntentStatus.Acted
                                  || shown == PartnerIntentStatus.Thinking && s.PrevStatus is PartnerIntentStatus.Waiting or PartnerIntentStatus.Acted;
                blocks.Add(new PartnerBlockText(
                    s.Name,
                    Status(s, shown),
                    hasOptions ? s.Options : Array.Empty<IntentOption>(),
                    HistoryLine(s.History, historyN) ?? (historyN > 0 ? s.RemoteHistoryLine : null)));
            }
        }

        var humans = new List<HumanBlockText>();
        IReadOnlyList<TeamRankedMove> teamMoves = Array.Empty<TeamRankedMove>();
        bool teamMovesStale = false;
        string? teamBest = null;
        bool stale = false;
        string? note = null;
        if (MpAdviceViews.ShowsTeam(view))
        {
            if (!board.GlobalSupported)
            {
                note = L10n.T("Teammates' moves and the team's best move need a team model (global actions); this server scores one seat at a time.");
            }
            else if (!board.InCombat)
            {
                note = L10n.T("Teammates' moves and the team's best move: in combat only.");
            }
            else
            {
                foreach ((int _, HumanSuggestion h) in board.Humans)
                {
                    humans.Add(new HumanBlockText(h.Name, h.Options, !board.IsCurrent(h)));
                }
                if (board.TeamMoves.Count > 0)
                {
                    teamMoves = board.TeamMoves;
                    teamMovesStale = !board.IsTeamMovesCurrent;
                }
                if (board.TeamBest is { } tb)
                {
                    stale = !board.IsTeamBestCurrent;
                    teamBest = L10n.F("Team best: {0} · {1} {2}", tb.SeatName, tb.Label, Pct(tb.Prob));
                    if (stale)
                    {
                        teamBest += " " + L10n.T("(stale)");
                    }
                }
                else if (teamMoves.Count == 0)
                {
                    note = L10n.T("Team view: waiting for the next model reply…");
                }
            }
        }
        return new PartnerIntentViewText(blocks, humans, teamMoves, teamMovesStale, teamBest, stale, note);
    }
}
