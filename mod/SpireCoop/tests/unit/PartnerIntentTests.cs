// PartnerIntentTests.cs -- the multiplayer Advice view's pure logic
// (PartnerIntent.cs): ranking a reply's probabilities (seat-filtered and
// global frames), the per-seat board (status, staleness, history ring), the
// view setting's run-type rules and the panel's words.

using SpireMentor;

internal static class PartnerIntentTests
{
    private static string Rows(IEnumerable<IntentRow> rows) =>
        string.Join(",", rows.Select(r => r.IsWait ? $"W:{r.Prob:0.00}" : $"{r.Row}:{r.Prob:0.00}"));

    public static void Run(Action<string, string?, string?> check)
    {
        string? savedOverride = L10n.Override;
        L10n.Override = "en";
        try
        {
            Ranking(check);
            Board(check);
            Views(check);
            Text(check);
            RemoteFriend(check);
        }
        finally
        {
            L10n.Override = savedOverride;
        }
    }

    private static void Ranking(Action<string, string?, string?> check)
    {
        // Seat-filtered frame: every row is the seat's own; the trailing WAIT slot is a real probability.
        var m1 = new List<double> { 0.10, 0.45, 0.0, 0.15, 0.30 };
        check("intent: seat frame ranks own rows + WAIT, drops masked",
            Rows(PartnerIntentRanking.OwnRows(m1, 4, null, 1)), "1:0.45,W:0.30,3:0.15,0:0.10");
        check("intent: seat frame without WAIT slot",
            Rows(PartnerIntentRanking.OwnRows(new List<double> { 0.2, 0.8 }, 2, null, 0)), "1:0.80,0:0.20");
        check("intent: ties keep row order",
            Rows(PartnerIntentRanking.OwnRows(new List<double> { 0.25, 0.25, 0.5 }, 3, null, 0)), "2:0.50,0:0.25,1:0.25");

        // Global frame: probs over every seat's rows; own rows keep team-wide probs; trailing slot ignored.
        var g = new List<double> { 0.30, 0.10, 0.20, 0.40, 0.40 /* WAIT slot repeats team best */ };
        int[] seats = { 0, 1, 1, 0 };
        check("intent: global frame keeps team-wide probs for own rows",
            Rows(PartnerIntentRanking.OwnRows(g, 4, seats, 1)), "2:0.20,1:0.10");
        check("intent: global team best is the team-wide argmax",
            PartnerIntentRanking.TeamBest(g, 4, seats)?.ToString(), new TeamBestRow(3, 0, 0.40).ToString());
        check("intent: team best first max on ties",
            PartnerIntentRanking.TeamBest(new List<double> { 0.5, 0.5 }, 2, new[] { 1, 0 })?.Row.ToString(), "0");
        check("intent: no team best without rowSeats",
            PartnerIntentRanking.TeamBest(g, 4, null)?.ToString() ?? "null", "null");
        SortedDictionary<int, List<IntentRow>> bySeat = PartnerIntentRanking.RowsBySeat(g, 4, seats);
        check("intent: rows by seat, raw probs, best first",
            string.Join(" | ", bySeat.Select(kv => $"{kv.Key}: {Rows(kv.Value)}")), "0: 3:0.40,0:0.30 | 1: 2:0.20,1:0.10");
        List<TeamBestRow> teamAll = PartnerIntentRanking.TeamAllRows(g, 4, seats);
        check("intent: team all rows sorted across seats",
            string.Join(",", teamAll.Select(r => $"s{r.Seat}r{r.Row}:{r.Prob:0.00}")), "s0r3:0.40,s0r0:0.30,s1r2:0.20,s1r1:0.10");

        check("intent: mark follows vote", PartnerIntentRanking.MarkFor(true, "follow_human_map", false).ToString(), "FollowsVote");
        check("intent: mark avoids relic", PartnerIntentRanking.MarkFor(true, "avoid_human_treasure", true).ToString(), "AvoidsRelic");
        check("intent: unchanged assist + watchdog", PartnerIntentRanking.MarkFor(false, "follow_human_event", true).ToString(), "Watchdog");
        check("intent: plain pick", PartnerIntentRanking.MarkFor(false, null, false).ToString(), "None");
    }

    private static void Board(Action<string, string?, string?> check)
    {
        var b = new PartnerIntentBoard();
        b.OnTick(7, globalSupported: true);
        b.OnCombatStarted();
        var opts = new List<IntentOption> { new("Zap → Nibbit", 0.45), new("Dualcast", 0.30), new("Defend", 0.15), new("Strike", 0.1) };

        b.OnQuerySent(1, "AI partner 2 (Defect)", now: 10.0);
        PartnerSeatIntent s = b.Seat(1)!;
        check("board: young query shows the previous status", b.ShownStatus(s, 10.1).ToString(), "Idle");
        check("board: query older than the threshold shows thinking", b.ShownStatus(s, 10.5).ToString(), "Thinking");

        b.OnWait(1, opts, "Crab", now: 11.0);
        check("board: wait keeps top 3 without wait row", s.Options.Count.ToString(), "3");
        check("board: wait status words", PartnerIntentText.Status(s, b.ShownStatus(s, 11.0)), "waiting for Crab to act first");
        var waitOpts = new List<IntentOption> { new("wait for Crab: Bash", 0.38, IsWait: true), new("Beam Cell", 0.12), new("Chill", 0.09), new("Defend", 0.05), new("Strike", 0.02) };
        b.OnWait(1, waitOpts, "Crab", now: 11.5);
        check("board: wait row + top 3 own moves kept (4 total)", $"{s.Options.Count}/{s.Options[0].IsWait}/{s.Options[0].Prob:0.00}", "4/True/0.38");

        b.OnActed(1, opts, new PartnerHistoryEntry("Zap → Nibbit", 0.45, 1, PartnerActionMark.None), now: 12.0);
        check("board: acted status words", PartnerIntentText.Status(s, b.ShownStatus(s, 12.0)), "just played: Zap → Nibbit 45%");
        b.OnQuerySent(1, "AI partner 2 (Defect)", now: 12.05);
        b.OnQueryDropped(1);
        check("board: dropped query returns to the previous status", s.Status.ToString(), "Acted");

        for (int i = 0; i < PartnerIntentBoard.HistoryCap + 5; i++)
        {
            b.OnActed(1, opts, new PartnerHistoryEntry($"c{i}", 0.5, 1, PartnerActionMark.None), now: 13.0);
        }
        check("board: history capped", s.History.Count.ToString(), PartnerIntentBoard.HistoryCap.ToString());
        check("board: history keeps the newest", s.History[^1].Label, $"c{PartnerIntentBoard.HistoryCap + 4}");

        b.OnTurnStarted();
        check("board: new turn clears the intent", $"{s.Status}/{s.Options.Count}", "Idle/0");
        check("board: new turn keeps the combat history", (s.History.Count > 0).ToString(), "True");
        b.OnCombatEnded();
        check("board: combat end clears the history", s.History.Count.ToString(), "0");

        // Out of combat an old intent reads as idle.
        b.OnActed(1, opts, new PartnerHistoryEntry("Card reward: Zap", 0.6, -1, PartnerActionMark.None), now: 100.0);
        check("board: fresh out-of-combat intent", b.ShownStatus(s, 110.0).ToString(), "Acted");
        check("board: old out-of-combat intent is idle", b.ShownStatus(s, 100.0 + PartnerIntentBoard.OutOfCombatStaleSeconds + 1).ToString(), "Idle");

        // Team best is current only for the board epoch it was computed on.
        b.OnCombatStarted();
        b.OnTeamBest(new TeamBestIntent("Crab", "Bash → Nibbit", 0.38, 7));
        check("board: team best current", b.IsTeamBestCurrent.ToString(), "True");
        b.OnTick(8, globalSupported: true);
        check("board: team best stale after a board change", b.IsTeamBestCurrent.ToString(), "False");
        b.OnTurnStarted();
        check("board: new turn drops team best", (b.TeamBest == null).ToString(), "True");
    }

    private static void Views(Action<string, string?, string?> check)
    {
        check("view: with AI default", MpAdviceViews.Effective(MpAdviceViews.WithAiDefault, MpAdviceViews.HumansDefault, true).ToString(), "AiAndMe");
        check("view: humans default", MpAdviceViews.Effective(MpAdviceViews.WithAiDefault, MpAdviceViews.HumansDefault, false).ToString(), "Me");
        check("view: unknown word -> default", MpAdviceViews.Effective("bogus", "ai", true).ToString(), "AiAndMe");
        check("view: AI-only word ignored without AI", MpAdviceViews.Effective("ai", "ai", false).ToString(), "Me");
        check("view: all without AI", MpAdviceViews.Effective("ai", "all", false).ToString(), "All");
        check("view: choices with AI", string.Join(",", MpAdviceViews.Choices(true)), "Ai,AiAndMe,All");
        check("view: choices all-human", string.Join(",", MpAdviceViews.Choices(false)), "Me,All");
        check("view: cycle with AI",
            string.Join(">", new[] { MpAdviceView.Ai, MpAdviceView.AiAndMe, MpAdviceView.All }.Select(v => MpAdviceViews.Next(v, true))),
            "AiAndMe>All>Ai");
        check("view: cycle humans", $"{MpAdviceViews.Next(MpAdviceView.Me, false)}>{MpAdviceViews.Next(MpAdviceView.All, false)}", "All>Me");
        check("view: keys round-trip",
            string.Join(",", Enum.GetValues<MpAdviceView>().Select(v =>
                MpAdviceViews.Effective(MpAdviceViews.Key(v), MpAdviceViews.Key(v), v is MpAdviceView.Ai or MpAdviceView.AiAndMe or MpAdviceView.All) == v)),
            "True,True,True,True");
        check("view: what each shows",
            string.Join(" ", Enum.GetValues<MpAdviceView>().Select(v =>
                $"{v}:{(MpAdviceViews.ShowsMyAdvice(v) ? "m" : "")}{(MpAdviceViews.ShowsPartners(v) ? "p" : "")}{(MpAdviceViews.ShowsTeam(v) ? "t" : "")}")),
            "Me:m Ai:p AiAndMe:mp All:mpt");
    }

    private static void Text(Action<string, string?, string?> check)
    {
        check("text: pct", PartnerIntentText.Pct(0.454), "45%");
        check("text: tiny pct", PartnerIntentText.Pct(0.001), "<1%");
        check("text: arrow", PartnerIntentText.Label("Zap -> Nibbit"), "Zap → Nibbit");
        var history = new List<PartnerHistoryEntry>
        {
            new("Defend", 0.62, 1, PartnerActionMark.None),
            new("Coolheaded", 0.30, 1, PartnerActionMark.Watchdog),
            new("Zap → Nibbit", 0.45, 1, PartnerActionMark.FollowsVote),
        };
        check("text: history newest first, marks",
            PartnerIntentText.HistoryLine(history, 5), "Recent: Zap → Nibbit 45% (follows vote) · Coolheaded 30% (watchdog) · Defend 62%");
        check("text: history capped at n", PartnerIntentText.HistoryLine(history, 1), "Recent: Zap → Nibbit 45% (follows vote)");
        check("text: history hidden at 0", PartnerIntentText.HistoryLine(history, 0) ?? "null", "null");

        var b = new PartnerIntentBoard();
        b.OnTick(3, globalSupported: false);
        b.OnCombatStarted();
        b.OnActed(1, new List<IntentOption> { new("Zap → Nibbit", 0.45) },
            new PartnerHistoryEntry("Zap → Nibbit", 0.45, 1, PartnerActionMark.None), now: 5.0);
        PartnerIntentViewText aiOnly = PartnerIntentText.Build(b, 5.0, MpAdviceView.Ai, 5);
        check("build: AI view has the partner, no team part",
            $"{aiOnly.Partners.Count}/{aiOnly.Humans.Count}/{aiOnly.TeamBest ?? "-"}/{aiOnly.TeamNote ?? "-"}", "1/0/-/-");
        check("build: partner block", $"{aiOnly.Partners[0].Status} | {aiOnly.Partners[0].Options.Count} | {aiOnly.Partners[0].History}",
            "just played: Zap → Nibbit 45% | 1 | Recent: Zap → Nibbit 45%");
        check("build: Me view hides partners", PartnerIntentText.Build(b, 5.0, MpAdviceView.Me, 5).IsEmpty.ToString(), "True");
        check("build: All view on a seat-only model notes it",
            (PartnerIntentText.Build(b, 5.0, MpAdviceView.All, 5).TeamNote ?? "").StartsWith("Teammates' moves and the team's best move need a team model").ToString(), "True");

        b.OnTick(3, globalSupported: true);
        b.OnHumanSuggestion(0, new HumanSuggestion("Crab", new List<IntentOption> { new("Bash → Nibbit", 0.38), new("Defend", 0.1), new("Strike", 0.05), new("Inflame", 0.01) }, 3));
        b.OnTeamMoves(new List<TeamRankedMove>
        {
            new(0, "Crab", IsLocal: true, IsAi: false, "Bash → Nibbit", 0.38),
            new(1, "AI partner 2 (Defect)", IsLocal: false, IsAi: true, "Beam Cell", 0.12),
        }, 3);
        b.OnTeamBest(new TeamBestIntent("Crab", "Bash → Nibbit", 0.38, 3));
        PartnerIntentViewText all = PartnerIntentText.Build(b, 5.0, MpAdviceView.All, 5);
        check("build: All view team moves + humans + team best",
            $"{all.TeamMoves.Count}/{all.TeamMovesStale}/{all.Humans[0].Header}/{all.Humans[0].Options.Count}/{all.Humans[0].Stale}/{all.TeamBest}/{all.TeamBestStale}",
            "2/False/Crab/3/False/Team best: Crab · Bash → Nibbit 38%/False");
        b.OnTick(4, globalSupported: true);
        PartnerIntentViewText stale = PartnerIntentText.Build(b, 5.0, MpAdviceView.All, 5);
        check("build: stale after the board moves", $"{stale.TeamMovesStale}/{stale.Humans[0].Stale}/{stale.TeamBest}", "True/True/Team best: Crab · Bash → Nibbit 38% (stale)");
        b.OnCombatEnded();
        check("build: All view out of combat notes it",
            PartnerIntentText.Build(b, 5.0, MpAdviceView.All, 5).TeamNote, "Teammates' moves and the team's best move: in combat only.");

        L10n.Override = "zh";
        check("text: zh verbs", PartnerIntentText.Label("End turn"), "结束回合");
        check("text: zh open chest", PartnerIntentText.Label("Open chest"), "打开宝箱");
        check("text: zh status", PartnerIntentText.Status(new PartnerSeatIntent { WaitForName = "螃蟹" }, PartnerIntentStatus.Waiting), "等待 螃蟹 先行动");
        check("text: zh view names", string.Join("/", Enum.GetValues<MpAdviceView>().Select(MpAdviceViews.Describe)), "我的视角/只看 AI/AI + 我/全局");
    }

    /// <summary>A co-op friend's board, fed by the host's snapshots (MpAdviceSyncManager):
    /// wait target + awaited move, the voters an AI waits on, the host's history line.</summary>
    private static void RemoteFriend(Action<string, string?, string?> check)
    {
        L10n.Override = "en";
        var b = new PartnerIntentBoard();
        b.OnCombatStarted();
        b.OnRemotePartnerSnapshot(1, "AI-1", PartnerIntentStatus.Waiting, PartnerHold.FirstPlay,
            new List<IntentOption> { new("wait for you: Bash → Nibbit", 0.6, true), new("Strike", 0.3, false) },
            "you", 0, "Bash → Nibbit", "Recent: Defend 40%", null, 1.0);
        PartnerSeatIntent s = b.Seat(1)!;
        check("remote: waits on a seat and a move", PartnerIntentText.Status(s, PartnerIntentStatus.Waiting),
            "waiting for you to play first: Bash → Nibbit");
        check("remote: wait seat kept", s.WaitForSeat?.ToString(), "0");
        PartnerIntentViewText view = PartnerIntentText.Build(b, 1.0, MpAdviceView.AiAndMe, 5);
        check("remote: host history line shown when this board has none", view.Partners[0].History, "Recent: Defend 40%");
        check("remote: history hidden when the setting is 0", PartnerIntentText.Build(b, 1.0, MpAdviceView.AiAndMe, 0).Partners[0].History, null);
        check("remote: wait option first", view.Partners[0].Options[0].IsWait.ToString(), "True");

        b.OnRemotePartnerSnapshot(1, "AI-1", PartnerIntentStatus.Held, PartnerHold.HumanVotes,
            new List<IntentOption>(), null, null, null, null, "Alice, Bob", 2.0);
        check("remote: AI waits on named voters", PartnerIntentText.Status(b.Seat(1)!, PartnerIntentStatus.Held),
            "waiting for Alice, Bob to vote");
        b.OnRemotePartnerSnapshot(1, "AI-1", PartnerIntentStatus.Held, PartnerHold.EndTurn,
            new List<IntentOption>(), null, null, null, null, "Alice", 3.0);
        check("remote: voters only while holding for the vote", b.Seat(1)!.WaitingVoters, null);

        b.OnTurnStarted();
        check("remote: a new turn clears the wait target", $"{b.Seat(1)!.WaitForSeat?.ToString() ?? "-"}/{b.Seat(1)!.WaitForMove ?? "-"}", "-/-");

        // Host side: a WAIT with a target, then the AI acts -> target cleared.
        var host = new PartnerIntentBoard();
        host.OnWait(2, new List<IntentOption> { new("wait", 0.5, true) }, "Crab", 1.0, 0, "Bash → Nibbit");
        check("host: OnWait records seat + move", $"{host.Seat(2)!.WaitForSeat}/{host.Seat(2)!.WaitForMove}", "0/Bash → Nibbit");
        host.OnActed(2, new List<IntentOption>(), new PartnerHistoryEntry("Strike", 0.4, 1, PartnerActionMark.None), 2.0);
        check("host: acting clears the wait target", $"{host.Seat(2)!.WaitForSeat?.ToString() ?? "-"}/{host.Seat(2)!.WaitForMove ?? "-"}", "-/-");

        L10n.Override = "zh";
        check("remote: zh wait move", PartnerIntentText.Status(new PartnerSeatIntent { WaitForName = "你", WaitForMove = "痛击" }, PartnerIntentStatus.Waiting), "正在等 你 先打：痛击");
        L10n.Override = "en";
    }
}
