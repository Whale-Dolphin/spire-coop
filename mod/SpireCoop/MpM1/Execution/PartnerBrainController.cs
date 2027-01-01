using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireMentor;
using Sts2AiMp.Core.Config;
using Sts2AiMp.Core.Coordination;
using Sts2AiMp.Core.Perspective;
using Sts2AiMp.Core.Protocol;
using Sts2AiMp.Mod.Encoding;
using Sts2AiMp.Mod.Entry;
using Sts2AiMp.Mod.Transport;

namespace Sts2AiMp.Mod.Execution;

/// <summary>
/// Coordinates per-seat ObsEncoder framing, model-driven WAIT / deadlock resolution,
/// nested remote prompts (CardSelect / CardReward / Bundle / Crystal), local Python
/// inference queries, and synced-queue execution on the Godot main thread.
///
/// Threading invariant:
///   - All game-state reads, WaitCoordinator mutations, and INetMessage sends happen on the
///     Godot main thread (async replies marshal back via <c>Callable.From(...).CallDeferred()</c>).
/// </summary>
internal sealed class PartnerBrainController
{
    private readonly InferenceClient _client;
    private readonly ClientObsStateProvider _stateProvider;
    private readonly ClientDecisionBuilder _builder;
    private readonly SyncedActionDispatcher _dispatcher;
    private readonly PartnerChoiceResolver _choiceResolver;
    private readonly Dictionary<int, IVirtualPartnerPeer> _partnersBySeat = new();
    private readonly HashSet<int> _inflightSeats = new();
    private readonly HumanFirstWaitTracker _humanFirst = new();
    /// <summary>Consecutive WAIT replies per seat this turn (DECISION_REQUEST wait_streak).</summary>
    private readonly Dictionary<int, int> _waitStreak = new();
    // Wall-clock start of each seat's current WAIT (watchdog for missed wake-up events).
    private readonly Dictionary<int, double> _waitStartedAt = new();
    private const double MaxWaitSeconds = 20.0;
    // Seats the wait watchdog just released: their next action is marked "(watchdog)" in the HUD.
    private readonly HashSet<int> _watchdogReleased = new();

    /// <summary>The HUD's AI-teammates & global-team cache (MpTeamView); rendered inside SimHud.</summary>
    private static PartnerIntentBoard Board => MpTeamView.Board;

    private ClientObsEncoder? _encoder;
    private WaitCoordinator? _waitCoord;
    private ModSettings _settings;
    private AbstractRoom? _lastRoom;
    private CombatState? _activeCombatState;
    private int _activeCombatRound = -1;
    private int _activeCombatTurnSum = -1;
    private int _episodeId;
    private int _dumpCounter;
    private int _paceGoTurn = -1;
    private int _paceLoggedTurn = -1;
    private bool? _lastLoggedCommUsed;

    public PartnerBrainController(
        InferenceClient client,
        ClientObsStateProvider stateProvider,
        ClientDecisionBuilder builder,
        SyncedActionDispatcher dispatcher,
        PartnerChoiceResolver choiceResolver,
        ModSettings settings)
    {
        _client = client;
        _stateProvider = stateProvider;
        _builder = builder;
        _dispatcher = dispatcher;
        _choiceResolver = choiceResolver;
        _settings = settings;
    }

    public WaitCoordinator? WaitCoordinator => _waitCoord;
    public ClientObsEncoder? Encoder => _encoder;
    public int EpisodeId => _episodeId;
    public bool? LastCommUsed => _lastLoggedCommUsed;

    public bool TriggerPartnerGo()
    {
        bool released = false;
        int currentTurn = -1;
        if (CombatManager.Instance.DebugOnlyGetState() is { } combat)
        {
            currentTurn = combat.RoundNumber;
        }
        if (currentTurn >= 0 && _paceGoTurn != currentTurn)
        {
            foreach (SimAiPartner p in SimAiPartner.All)
            {
                if (p.Brain.Waiting is PartnerWait.FirstPlay or PartnerWait.EndTurn)
                {
                    _paceGoTurn = currentTurn;
                    p.Brain.SetWaiting(PartnerWait.None);
                    released = true;
                }
            }
        }
        if (_waitCoord != null)
        {
            bool anyModelWaiting = false;
            for (int s = 0; s < _waitCoord.SeatCount; s++)
            {
                if (_waitCoord.GetSeat(s).Waiting)
                {
                    anyModelWaiting = true;
                    break;
                }
            }
            if (anyModelWaiting)
            {
                _waitCoord.TriggerPartnerGo();
                foreach (SimAiPartner p in SimAiPartner.All)
                {
                    if (p.Brain.Waiting == PartnerWait.SetupHold)
                    {
                        p.Brain.SetWaiting(PartnerWait.None);
                    }
                }
                released = true;
            }
        }
        return released;
    }

    public IVirtualPartnerPeer? PeerForSeat(int seat) =>
        _partnersBySeat.TryGetValue(seat, out IVirtualPartnerPeer? peer) ? peer : null;

    public void AttachEncoder(ClientObsEncoder encoder)
    {
        _encoder = encoder;
        _encoder.EnableL3SelfCheck = _settings.L3SelfCheck;
    }

    public void UpdateSettings(ModSettings settings)
    {
        _settings = settings;
        if (_encoder != null)
        {
            _encoder.EnableL3SelfCheck = settings.L3SelfCheck;
        }
    }

    public void ConfigureSession(SeatControlMode[] seatModes, IEnumerable<IVirtualPartnerPeer> partners)
    {
        _episodeId++;
        _waitCoord = new WaitCoordinator(seatModes);
        _partnersBySeat.Clear();
        foreach (IVirtualPartnerPeer p in partners)
        {
            if (p.SeatIndex >= 0)
            {
                _partnersBySeat[p.SeatIndex] = p;
            }
        }
        _inflightSeats.Clear();
        _humanFirst.Reset();
        _waitStreak.Clear();
        _watchdogReleased.Clear();
        Board.Reset();
        SimHud.Instance.EnsureMultiplayerHud();
        _activeCombatState = null;
        _activeCombatRound = -1;
        _activeCombatTurnSum = -1;
        _paceGoTurn = -1;
        _paceLoggedTurn = -1;
        _lastLoggedCommUsed = null;
        _lastRoom = RunManager.Instance?.DebugOnlyGetState()?.CurrentRoom;
        _dispatcher.ResetForNewRun();
        _choiceResolver.Reset();
        _stateProvider.OnNewRun();

        if (_client.IsConnected)
        {
            _ = _client.SendStateEventAsync(new StateEventMessage
            {
                Event = "run_started",
                Seat = -1,
                BoardEpoch = _waitCoord.BoardEpoch,
            });
        }
    }

    public void OnTeammateActed(int actorSeat)
    {
        _waitCoord?.OnTeammateActed(actorSeat);
        if (_client.IsConnected && _waitCoord != null)
        {
            _ = _client.SendStateEventAsync(new StateEventMessage
            {
                Event = "teammate_acted",
                Seat = actorSeat,
                BoardEpoch = _waitCoord.BoardEpoch,
            });
        }
    }

    public void OnSeatEndedTurn(int actorSeat)
    {
        _waitCoord?.OnSeatEndedTurn(actorSeat);
        if (_client.IsConnected && _waitCoord != null)
        {
            _ = _client.SendStateEventAsync(new StateEventMessage
            {
                Event = "teammate_ended_turn",
                Seat = actorSeat,
                BoardEpoch = _waitCoord.BoardEpoch,
            });
        }
    }

    /// <summary>
    /// Called periodically on the Godot main thread.
    /// Serves nested remote prompts (CardSelect / CardReward / Bundle / Crystal / MEND) BEFORE
    /// checking <c>IsHostQueueIdle()</c> because combat/hook prompts pause the running GameAction
    /// until <c>PlayerChoiceMessage</c> arrives.
    /// </summary>
    public void TickMainThread()
    {
        if (!SyncedActionDispatcher.IsMultiplayerActive || !_client.IsConnected || _waitCoord == null || _encoder == null)
        {
            return;
        }
        RunState? run = RunManager.Instance.DebugOnlyGetState();
        if (run == null)
        {
            return;
        }

        // Detect room transitions and reset per-room seat flags (Proceeded / Rest / Treasure).
        if (!ReferenceEquals(run.CurrentRoom, _lastRoom))
        {
            _lastRoom = run.CurrentRoom;
            _stateProvider.OnRoomEntered();
            _choiceResolver.OnRoomEntered();
        }

        SyncCombatLifecycle(run);
        Board.OnTick(_waitCoord.BoardEpoch, _client.LastHandshake?.GlobalActions == true);

        bool isHost = RunManager.Instance?.NetService?.Type == MegaCrit.Sts2.Core.Multiplayer.Game.NetGameType.Host;
        bool effectiveCommMode = _settings.CommMode && isHost && (_client.LastHandshake?.SupportsComm == true);

        // 1. Immediate deterministic responses (MEND target callback, hand revalidation, empty prompts).
        for (int seat = 0; seat < run.Players.Count; seat++)
        {
            if (_partnersBySeat.TryGetValue(seat, out IVirtualPartnerPeer? p) && p.IsConnected)
            {
                _choiceResolver.TryResolveImmediate(p, seat);
            }
        }

        // 2. Model-driven nested prompts (CardSelect / Bundle / CardReward / Crystal).
        //    Served BEFORE IsHostQueueIdle() so combat/hook CardSelect prompts never deadlock.
        for (int seat = 0; seat < run.Players.Count; seat++)
        {
            if (!_partnersBySeat.TryGetValue(seat, out IVirtualPartnerPeer? peer) || !peer.IsConnected)
            {
                continue;
            }
            if (_inflightSeats.Contains(seat))
            {
                continue;
            }
            Player seatPlayer = run.Players[seat];
            Decision? nestedDecision = ClientDecisionBuilder.RunWithSeatContext(
                seatPlayer,
                () => _builder.BuildPendingPromptForSeat(_encoder.RunContext, seat));
            if (nestedDecision == null || nestedDecision.Actions.Count == 0)
            {
                continue;
            }

            (object? promptToken, int promptStep) = _choiceResolver.GetPendingPromptStamp(seat);
            SubmitDecision(
                seat,
                peer,
                run,
                seatPlayer,
                nestedDecision,
                inCombat: CombatManager.Instance.IsInProgress,
                effectiveCommMode,
                isNestedPrompt: true,
                promptToken,
                promptStep);
        }

        // 3. Normal room-level & combat decisions require an idle host action queue.
        if (!SyncedActionDispatcher.IsHostQueueIdle())
        {
            return;
        }

        bool inCombat = CombatManager.Instance.IsInProgress;
        int localSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
        if (!inCombat)
        {
            foreach (SimAiPartner partner in SimAiPartner.All)
            {
                partner.Brain.SetWaiting(PartnerWait.None);
            }
        }
        for (int seat = 0; seat < run.Players.Count; seat++)
        {
            if (!_partnersBySeat.TryGetValue(seat, out IVirtualPartnerPeer? peer) || !peer.IsConnected)
            {
                continue;
            }
            if (_inflightSeats.Contains(seat))
            {
                continue;
            }
            Player seatPlayer = run.Players[seat];
            if (!inCombat)
            {
                if (RefollowHumanMapVote(seat, peer, run))
                {
                    // This seat already follows a human vote, or the follow vote is in flight.
                    // Do not let the policy's independent travel action replace it this tick.
                    continue;
                }
            }
            if (inCombat)
            {
                PartnerWait paceWait = CheckHumanFirstPaceGate(seatPlayer);
                if (paceWait != PartnerWait.None)
                {
                    SetPartnerWaiting(peer, paceWait);
                    Board.OnHeld(seat, MpM1AdviceMapper.SeatName(run, seat),
                        paceWait == PartnerWait.EndTurn ? PartnerHold.EndTurn : PartnerHold.FirstPlay, NowSeconds());
                    continue;
                }
                if (!_waitCoord.ShouldQuerySeat(seat))
                {
                    SetPartnerWaiting(peer, _waitCoord.GetSeat(seat).Waiting ? PartnerWait.SetupHold : PartnerWait.None);
                    continue;
                }
                SetPartnerWaiting(peer, PartnerWait.None);
            }

            Decision? decision = ClientDecisionBuilder.RunWithSeatContext(
                seatPlayer,
                () => _builder.BuildForSeat(_encoder.RunContext, seat, localSeat));
            if (decision == null || decision.Actions.Count == 0)
            {
                continue;
            }

            bool isNested = decision.Nested;
            if (!inCombat && !isNested)
            {
                // Mirror SpireHost RunDriver.AutoGold: auto-claim GoldReward before querying the
                // neural policy (which never sees GoldReward during training).
                int autoGoldIdx = ClientDecisionBuilder.FindAutoGoldActionIndex(decision);
                if (autoGoldIdx >= 0)
                {
                    LegalAction autoGold = decision.Actions[autoGoldIdx];
                    _dispatcher.DispatchLegalAction(peer, run, seatPlayer, decision, autoGold, _stateProvider, _choiceResolver);
                    continue;
                }
            }
            if (!inCombat && !isNested && ShouldHoldForHumanVotes(seat, peer, run, decision))
            {
                Board.OnHeld(seat, MpM1AdviceMapper.SeatName(run, seat), PartnerHold.HumanVotes, NowSeconds());
                continue;
            }
            bool isTreasureRelicVote = !inCombat
                && !isNested
                && decision.Kind == DecisionKind.Treasure
                && decision.SubKind == (int)TreasurePhase.Relic;
            if (isTreasureRelicVote && _inflightSeats.Count > 0)
            {
                // Serialize treasure relic votes across AI partners so each subsequent seat
                // sees prior teammates' recorded votes and avoids relic collisions.
                break;
            }
            (object? promptToken, int promptStep) = isNested ? _choiceResolver.GetPendingPromptStamp(seat) : (null, 0);
            SubmitDecision(
                seat,
                peer,
                run,
                seatPlayer,
                decision,
                inCombat,
                effectiveCommMode,
                isNested,
                promptToken,
                promptStep);

            // Issue one AI seat query at a time in combat (clean action ordering) and during
            // treasure relic voting (so avoid_teammate_treasure sees earlier picks).
            if (inCombat || isTreasureRelicVote)
            {
                break;
            }
        }
    }

    private void SubmitDecision(
        int seat,
        IVirtualPartnerPeer peer,
        RunState run,
        Player seatPlayer,
        Decision decision,
        bool inCombat,
        bool effectiveCommMode,
        bool isNestedPrompt,
        object? promptToken,
        int promptStep)
    {
        if (_encoder == null || _waitCoord == null)
        {
            return;
        }

        byte[] rawSpob = ClientDecisionBuilder.RunWithSeatContext(
            seatPlayer,
            () => _encoder.Encode(decision, _episodeId));

        // Global action table (team_global_b2/1, negotiated in HELLO_ACK): a room-level combat
        // frame keeps every seat's rows; the reply row must still belong to this seat
        // (checked against rowSeats in ApplyReplyOnMainThread). Otherwise Table.ACTIONS is
        // filtered to this seat only.
        bool globalActions = _client.LastHandshake?.GlobalActions == true
            && !isNestedPrompt
            && inCombat
            && decision.Kind == DecisionKind.Combat;
        byte[] seatSpob;
        int[] keptOrigIndices;
        int[]? rowSeats = null;
        if (globalActions)
        {
            seatSpob = SeatPerspectiveFilter.GlobalSpobForSeat(rawSpob, seat, out int[] seats);
            if (Array.IndexOf(seats, seat) < 0)
            {
                return;
            }
            rowSeats = seats;
            keptOrigIndices = Enumerable.Range(0, seats.Length).ToArray();
        }
        else
        {
            // Guarantee SPOB Table.ACTIONS belongs strictly to this seat.
            seatSpob = SeatPerspectiveFilter.FilterSpobActionsForSeat(rawSpob, seat, out keptOrigIndices);
            if (keptOrigIndices.Length == 0)
            {
                return;
            }
        }
        MaybeDumpFrame(seat, seatSpob);

        bool serverSupportsWait = _client.LastHandshake?.SupportsWait == true;
        bool allowWait = !isNestedPrompt
            && inCombat
            && (_settings.EnableWait || (globalActions && _settings.GlobalWait))
            && serverSupportsWait
            && _waitCoord.CanOfferWait(seat);
        ulong epoch = _waitCoord.BoardEpoch;

        List<TeammateCommEntry> comm = _builder.CollectTeammateComm(seat, effectiveCommMode);
        var meta = new DecisionRequestMeta
        {
            Seat = seat,
            NSeats = run.Players.Count,
            Mode = "partner",
            AllowWait = allowWait,
            CommMode = effectiveCommMode,
            BoardEpoch = epoch,
            TeammateComm = comm,
            WaitingRelSeats = _waitCoord.GetWaitingRelSeats(seat),
            WaitStreak = _waitStreak.TryGetValue(seat, out int streak) ? streak : 0,
            GlobalActions = globalActions,
            HumanSeats = Enumerable.Range(0, run.Players.Count).Where(s => !_partnersBySeat.ContainsKey(s)).ToArray(),
        };

        _inflightSeats.Add(seat);
        Board.OnQuerySent(seat, MpM1AdviceMapper.SeatName(run, seat), NowSeconds());
        _ = DispatchQueryAsync(
            seat,
            peer,
            run,
            seatPlayer,
            decision,
            keptOrigIndices,
            rowSeats,
            epoch,
            isNestedPrompt,
            promptToken,
            promptStep,
            meta,
            seatSpob);
        CommunityRecorder.Bind(meta, decision, keptOrigIndices);
    }

    private async Task DispatchQueryAsync(
        int seat,
        IVirtualPartnerPeer peer,
        RunState run,
        Player owner,
        Decision decision,
        int[] keptOrigIndices,
        int[]? rowSeats,
        ulong epoch,
        bool isNestedPrompt,
        object? promptToken,
        int promptStep,
        DecisionRequestMeta meta,
        byte[] spob)
    {
        try
        {
            DecisionReplyMessage reply = await _client
                .RequestDecisionAsync(meta, spob, TimeSpan.FromMilliseconds(_settings.InferenceTimeoutMs), CancellationToken.None)
                .ConfigureAwait(false);

            // Marshal back to Godot main thread before mutating WaitCoordinator or dispatching INetMessages.
            Callable.From(() => ApplyReplyOnMainThread(
                seat,
                peer,
                run,
                owner,
                decision,
                keptOrigIndices,
                rowSeats,
                epoch,
                isNestedPrompt,
                promptToken,
                promptStep,
                reply)).CallDeferred();
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[PartnerBrainController] Inference failed for {peer.Label}: {ex.Message}");
            Callable.From(() =>
            {
                _inflightSeats.Remove(seat);
                Board.OnQueryDropped(seat);
            }).CallDeferred();
        }
    }

    private void ApplyReplyOnMainThread(
        int seat,
        IVirtualPartnerPeer peer,
        RunState run,
        Player owner,
        Decision decision,
        int[] keptOrigIndices,
        int[]? rowSeats,
        ulong sentEpoch,
        bool isNestedPrompt,
        object? sentPromptToken,
        int sentPromptStep,
        DecisionReplyMessage reply)
    {
        bool recorded = false;
        try
        {
            if (_waitCoord == null)
            {
                return;
            }
            if (isNestedPrompt)
            {
                (object? curToken, int curStep) = _choiceResolver.GetPendingPromptStamp(seat);
                if (!ReferenceEquals(curToken, sentPromptToken) || curStep != sentPromptStep)
                {
                    return; // Prompt already answered or advanced; drop stale reply.
                }
            }
            else if (reply.BoardEpoch != _waitCoord.BoardEpoch || sentEpoch != _waitCoord.BoardEpoch)
            {
                return; // Board changed while inferring; drop stale reply cleanly.
            }

            if (reply.CommUsed != _lastLoggedCommUsed)
            {
                _lastLoggedCommUsed = reply.CommUsed;
                ModLog.Info($"[PartnerBrainController] Active comm mode: {(reply.CommUsed ? "comm_on" : "comm_off")} (seat={seat})");
            }

            recorded = RecordIntent(seat, run, decision, keptOrigIndices, rowSeats, reply);
            if (recorded)
            {
                MpAdviceSyncManager.Instance.OnPartnersChanged(run, _waitCoord.BoardEpoch);
            }
            if (reply.IsWait)
            {
                if (!isNestedPrompt)
                {
                    _waitStreak[seat] = (_waitStreak.TryGetValue(seat, out int streak) ? streak : 0) + 1;
                    if (reply.WaitFor is { } wf)
                    {
                        ModLog.Info($"[PartnerBrainController] {peer.Label} (seat {seat}) waits for seat {wf.Seat} row {wf.ActionIndex}{(wf.IsHuman ? " (human)" : "")}.");
                    }
                    _waitCoord.OnModelChoseWait(seat, reply.BoardEpoch);
                    SetPartnerWaiting(peer, _waitCoord.GetSeat(seat).Waiting ? PartnerWait.SetupHold : PartnerWait.None);
                }
                return;
            }
            if (reply.ActionIndex < 0 || reply.ActionIndex >= keptOrigIndices.Length)
            {
                ModLog.Warn($"[PartnerBrainController] Out-of-range action_index {reply.ActionIndex} for {peer.Label}.");
                return;
            }
            if (rowSeats != null && rowSeats[reply.ActionIndex] != seat)
            {
                ModLog.Warn($"[PartnerBrainController] Global reply row {reply.ActionIndex} belongs to seat {rowSeats[reply.ActionIndex]}, not {peer.Label} (seat {seat}); ignored.");
                return;
            }
            int origIdx = keptOrigIndices[reply.ActionIndex];
            if (origIdx < 0 || origIdx >= decision.Actions.Count)
            {
                return;
            }
            if (!isNestedPrompt)
            {
                _waitStreak.Remove(seat);
            }
            LegalAction chosen = decision.Actions[origIdx];
            _dispatcher.DispatchLegalAction(peer, run, owner, decision, chosen, _stateProvider, _choiceResolver);
        }
        catch (Exception ex)
        {
            ModLog.Error($"[PartnerBrainController] Dispatch error for {peer.Label}: {ex}");
        }
        finally
        {
            _inflightSeats.Remove(seat);
            if (!recorded)
            {
                Board.OnQueryDropped(seat);
            }
        }
    }

    /// <summary>
    /// Feed the HUD's AI-teammates panel from an applied reply: the seat's top
    /// rows with labels, WAIT target or the chosen action (history), and the
    /// team best of a global reply. Labels are computed here, on the main
    /// thread, so the panel only renders cached text. Never throws: the HUD
    /// must not cost the move. False when nothing was recorded (an invalid row).
    /// </summary>
    private bool RecordIntent(
        int seat,
        RunState run,
        Decision decision,
        int[] keptOrigIndices,
        int[]? rowSeats,
        DecisionReplyMessage reply)
    {
        try
        {
            double now = NowSeconds();
            int nRows = keptOrigIndices.Length;
            List<IntentRow> own = PartnerIntentRanking.OwnRows(reply.Probs, nRows, rowSeats, seat);
            var options = new List<IntentOption>();
            foreach (IntentRow r in own.Take(PartnerIntentBoard.TopK))
            {
                options.Add(new IntentOption(MpM1AdviceMapper.RowLabel(run, decision, r.IsWait ? -1 : keptOrigIndices[r.Row], seat), r.Prob, r.IsWait));
            }

            if (rowSeats != null && _waitCoord != null)
            {
                int localSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
                MpM1AdviceMapper.RecordTeamView(Board, run, decision, keptOrigIndices, rowSeats, reply.Probs,
                    _waitCoord.BoardEpoch, localSeat, s => _partnersBySeat.ContainsKey(s));
            }

            if (reply.IsWait)
            {
                int? waitSeat = reply.WaitFor is { Seat: >= 0 } wf && wf.Seat < run.Players.Count ? wf.Seat : null;
                string? waitFor = waitSeat is int ws ? MpM1AdviceMapper.SeatName(run, ws) : null;
                string? waitMove = null;
                // Global WAIT: the team's best move is the awaited teammate's. Always show it as a
                // real action row with its probability bar above this AI's own moves.
                if (rowSeats != null)
                {
                    if (waitFor != null && reply.WaitFor is { } w
                        && w.ActionIndex >= 0 && w.ActionIndex < nRows && w.ActionIndex < reply.Probs.Count)
                    {
                        string move = MpM1AdviceMapper.RowLabel(run, decision, keptOrigIndices[w.ActionIndex], w.Seat);
                        waitMove = move;
                        options.Insert(0, new IntentOption(L10n.F("wait for {0}: {1}", waitFor, move), reply.Probs[w.ActionIndex], IsWait: true));
                    }
                    else
                    {
                        double waitProb = reply.ActionProb > 0
                            ? reply.ActionProb
                            : reply.Probs.Count > nRows
                                ? reply.Probs[nRows]
                                : PartnerIntentRanking.TeamBest(reply.Probs, nRows, rowSeats)?.Prob ?? 0.0;
                        string waitLabel = waitFor != null
                            ? L10n.F("wait for {0} to play", waitFor)
                            : L10n.T("wait for teammate to play");
                        options.Insert(0, new IntentOption(waitLabel, waitProb, IsWait: true));
                    }
                }
                Board.OnWait(seat, options, waitFor, now, waitSeat, waitMove);
                return true;
            }
            if (reply.ActionIndex < 0 || reply.ActionIndex >= nRows
                || rowSeats != null && rowSeats[reply.ActionIndex] != seat)
            {
                return false; // ApplyReplyOnMainThread refuses this row too
            }
            double prob = own.Find(r => !r.IsWait && r.Row == reply.ActionIndex).Prob;
            (bool changed, string? reason) = AssistOverride(reply);
            var entry = new PartnerHistoryEntry(
                MpM1AdviceMapper.RowLabel(run, decision, keptOrigIndices[reply.ActionIndex], seat),
                prob,
                CombatManager.Instance.IsInProgress ? _activeCombatRound : -1,
                PartnerIntentRanking.MarkFor(changed, reason, _watchdogReleased.Remove(seat)));
            Board.OnActed(seat, options, entry, now);
            return true;
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[PartnerBrainController] HUD intent for seat {seat} skipped: {ex.Message}");
            return false;
        }
    }

    /// <summary>The reply's coop-assist override: (changed, "follow_human_map" | ...).</summary>
    private static (bool Changed, string? Reason) AssistOverride(DecisionReplyMessage reply)
    {
        if (reply.Assist is not { ValueKind: System.Text.Json.JsonValueKind.Object } a)
        {
            return (false, null);
        }
        bool changed = a.TryGetProperty("changed", out System.Text.Json.JsonElement c)
                       && c.ValueKind == System.Text.Json.JsonValueKind.True;
        string? reason = a.TryGetProperty("override", out System.Text.Json.JsonElement r)
                         && r.ValueKind == System.Text.Json.JsonValueKind.String
            ? r.GetString()
            : null;
        return (changed, reason);
    }

    private static double NowSeconds() => System.Environment.TickCount64 / 1000.0;

    private void SyncCombatLifecycle(RunState run)
    {
        if (_waitCoord == null)
        {
            return;
        }
        bool inCombat = CombatManager.Instance.IsInProgress;
        CombatState? cs = inCombat ? CombatManager.Instance.DebugOnlyGetState() : null;
        if (!inCombat || cs == null)
        {
            if (_activeCombatState != null)
            {
                _activeCombatState = null;
                _activeCombatRound = -1;
                _activeCombatTurnSum = -1;
                _waitCoord.OnCombatEnded();
                _watchdogReleased.Clear();
                Board.OnCombatEnded();
                if (_client.IsConnected)
                {
                    _ = _client.SendStateEventAsync(new StateEventMessage
                    {
                        Event = "combat_ended",
                        Seat = -1,
                        BoardEpoch = _waitCoord.BoardEpoch,
                    });
                }
            }
            return;
        }

        int n = Math.Min(run.Players.Count, _waitCoord.SeatCount);
        bool[] aliveMask = new bool[n];
        int turnSum = 0;
        for (int s = 0; s < n; s++)
        {
            aliveMask[s] = run.Players[s].Creature?.IsAlive == true;
            turnSum += run.Players[s].PlayerCombatState?.TurnNumber ?? 0;
        }

        if (!ReferenceEquals(cs, _activeCombatState))
        {
            _activeCombatState = cs;
            _activeCombatRound = cs.RoundNumber;
            _activeCombatTurnSum = turnSum;
            _waitStreak.Clear();
            _watchdogReleased.Clear();
            _waitCoord.OnCombatStarted(aliveMask);
            Board.OnCombatStarted();
            if (_client.IsConnected)
            {
                _ = _client.SendStateEventAsync(new StateEventMessage
                {
                    Event = "combat_started",
                    Seat = -1,
                    BoardEpoch = _waitCoord.BoardEpoch,
                });
            }
            return;
        }

        if (cs.RoundNumber != _activeCombatRound || turnSum != _activeCombatTurnSum)
        {
            _activeCombatRound = cs.RoundNumber;
            _activeCombatTurnSum = turnSum;
            _waitStreak.Clear();
            _watchdogReleased.Clear();
            _waitCoord.OnTurnStarted(cs.RoundNumber, aliveMask);
            Board.OnTurnStarted();
            if (_client.IsConnected)
            {
                _ = _client.SendStateEventAsync(new StateEventMessage
                {
                    Event = "turn_started",
                    Seat = -1,
                    BoardEpoch = _waitCoord.BoardEpoch,
                });
            }
        }

        List<Player>? extraTurnPlayers = CombatManager.Instance._turnState?.PlayersTakingExtraTurn;
        bool inExtraTurn = extraTurnPlayers != null && extraTurnPlayers.Count > 0;
        double now = System.Environment.TickCount64 / 1000.0;
        for (int s = 0; s < n; s++)
        {
            _waitCoord.SetSeatAlive(s, aliveMask[s]);
            bool excludedFromExtraTurn = inExtraTurn && !extraTurnPlayers!.Contains(run.Players[s]);
            bool ready = excludedFromExtraTurn || CombatManager.Instance.IsPlayerReadyToEndTurn(run.Players[s]);
            SeatTurnState st = _waitCoord.GetSeat(s);
            if (st.EndedTurn && !ready)
            {
                _waitCoord.OnSeatUndidEndTurn(s);
            }
            else if (!st.EndedTurn && ready && aliveMask[s])
            {
                // Safety net: an end-turn the action observer missed (or a seat excluded from
                // an extra turn) still releases waiting AIs.
                _waitCoord.OnSeatEndedTurn(s);
            }

            // Safety net: never let one WAIT outlive MaxWaitSeconds without any board change.
            if (st.Waiting)
            {
                if (!_waitStartedAt.TryGetValue(s, out double since))
                {
                    _waitStartedAt[s] = now;
                }
                else if (now - since > MaxWaitSeconds)
                {
                    st.Waiting = false;
                    st.ForcedNoWait = true;
                    _waitStartedAt.Remove(s);
                    _watchdogReleased.Add(s);
                    ModLog.Info($"[PartnerBrainController] seat {s} stops waiting: no board change for {MaxWaitSeconds:0} s.");
                }
            }
            else
            {
                _waitStartedAt.Remove(s);
            }
        }
    }

    /// <summary>
    /// Human-first vote timing (mp_m1_human_first_wait_s): on a multiplayer map travel vote, a
    /// shared event page or a treasure relic pick, hold this AI seat's request until every human
    /// seat (any seat without an AI partner) has voted, or the grace period from when this seat
    /// first saw the screen runs out. The per-seat votes come from the decision's SeatVotes,
    /// which ClientDecisionBuilder fills from the game's own vote state (MapSelectionSynchronizer
    /// .GetVote of the current map generation, EventSynchronizer.GetPlayerVote,
    /// TreasureRoomRelicSynchronizer.GetPlayerVote / HasVotedTreasure).
    /// </summary>
    private bool ShouldHoldForHumanVotes(int seat, IVirtualPartnerPeer peer, RunState run, Decision decision)
    {
        int n = run.Players.Count;
        bool[]? voted = null;
        string screenKey = "";
        bool requireAllHumans = false;
        if (n > 1 && decision.Kind == DecisionKind.Map && decision.Context is MapContext mc && mc.SeatVotes.Count == n)
        {
            voted = mc.SeatVotes.Select(v => v != null).ToArray();
            var cur = run.CurrentMapPoint?.coord;
            screenKey = VoteKeys.MapVote(run.CurrentActIndex, RunManager.Instance.MapSelectionSynchronizer.MapGenerationCount,
                cur?.row ?? -1, cur?.col ?? -1);
        }
        else if (decision.Kind == DecisionKind.Event && decision.Context is EventContext ec && ec.SeatVotes.Count == n)
        {
            // SeatVotes is only filled on an unfinished shared event page of a multiplayer run.
            voted = ec.SeatVotes.Select(v => v >= 0).ToArray();
            screenKey = VoteKeys.SharedEventVote(run.CurrentActIndex, run.ActFloor, ec.EventId,
                RunManager.Instance.EventSynchronizer._pageIndex);
        }
        else if (decision.Kind == DecisionKind.Treasure && decision.SubKind == (int)TreasurePhase.Relic
                 && decision.Context is TreasureContext tc && tc.SeatVotes.Count == n)
        {
            voted = tc.SeatVotes.Select(v => v >= 0).ToArray();
            requireAllHumans = true;
            screenKey = $"{VoteKeys.TreasureRelicVote(run.CurrentActIndex, run.ActFloor)}:r{RunManager.Instance.TreasureRoomRelicSynchronizer._currentRound}";
        }

        bool[] isHuman = new bool[n];
        for (int s = 0; s < n; s++)
        {
            isHuman[s] = !_partnersBySeat.ContainsKey(s);
        }
        HumanFirstStep step = _humanFirst.Step(
            seat,
            screenKey,
            isVoteScreen: voted != null,
            isHuman,
            voted ?? new bool[n],
            System.Environment.TickCount64 / 1000.0,
            _settings.HumanFirstWaitSeconds,
            requireAllHumans);
        if (step.WaitStarted)
        {
            ModLog.Info($"[PartnerBrainController] {peer.Label} (seat {seat}) waits for human votes on {screenKey} (up to {_settings.HumanFirstWaitSeconds:0.#} s).");
        }
        if (step.WaitEnded)
        {
            string reason = step.Verdict == HumanFirstVerdict.HumansVoted ? "humans_voted" : "grace_expired";
            ModLog.Info($"[PartnerBrainController] {peer.Label} (seat {seat}) stops waiting on {screenKey}: {reason} after {step.WaitedSeconds:0.0} s.");
        }
        return step.ShouldHold;
    }

    /// <summary>
    /// Keep an AI partner's map vote with the humans. If this AI has not voted yet, cast its
    /// first vote for the human leader; otherwise change its vote when the leader differs.
    /// The human leader is the node with most human votes. Ties keep the AI's current node,
    /// otherwise the lowest human seat's node. Returns true while this seat's map vote follows
    /// the human choice, so the policy cannot replace it in the same tick.
    /// </summary>
    private bool RefollowHumanMapVote(int seat, IVirtualPartnerPeer peer, RunState run)
    {
        int n = run.Players.Count;
        if (n <= 1 || (uint)seat >= (uint)n || _settings.HumanFirstWaitSeconds <= 0)
        {
            return false;
        }
        MapSelectionSynchronizer mapSync = RunManager.Instance.MapSelectionSynchronizer;
        int gen = mapSync.MapGenerationCount;
        // After loading a multiplayer run or completing a shared treasure, the run's player
        // roster can be ready one tick before MapSelectionSynchronizer has rebuilt its vote
        // slots. GetVote indexes that internal list by player slot and can throw during this
        // short transition. Skip the whole follow pass and retry on the next main-thread tick.
        if (!TryGetMapVote(mapSync, run.Players[seat], out MapVote? currentVote))
        {
            return false;
        }
        MapVote? mine = currentVote is MapVote current && current.mapGenerationCount == gen ? current : null;
        var counts = new Dictionary<MapCoord, int>();
        var firstSeat = new Dictionary<MapCoord, int>();
        for (int s = 0; s < n; s++)
        {
            if (_partnersBySeat.ContainsKey(s))
            {
                continue;
            }
            if (!TryGetMapVote(mapSync, run.Players[s], out MapVote? humanVote))
            {
                // Do not calculate a leader from a partial vote list while it is rebuilding.
                return false;
            }
            if (humanVote is MapVote hv && hv.mapGenerationCount == gen)
            {
                counts[hv.coord] = counts.TryGetValue(hv.coord, out int c) ? c + 1 : 1;
                if (!firstSeat.ContainsKey(hv.coord))
                {
                    firstSeat[hv.coord] = s;
                }
            }
        }
        if (counts.Count == 0)
        {
            return false;
        }
        int top = counts.Values.Max();
        if (mine is MapVote currentMine && counts.TryGetValue(currentMine.coord, out int mineCount) && mineCount == top)
        {
            return true;
        }
        MapCoord target = counts.Where(kv => kv.Value == top).OrderBy(kv => firstSeat[kv.Key]).First().Key;
        MapCoord cur = run.CurrentMapPoint?.coord ?? new MapCoord { row = -1, col = -1 };
        var vote = new MapVote { coord = target, mapGenerationCount = gen };
        if (mine == null)
        {
            // After a shared treasure, the map vote list can be empty even though the human
            // has already selected the next room. Send the AI's first vote directly to that
            // node. If a policy vote is already queued but not reflected by GetVote yet,
            // SendMapVote will be de-duplicated and SendMapVoteChange will correct it.
            bool sent = _dispatcher.SendMapVote(peer, run.CurrentActIndex, gen, cur.row, cur.col, vote);
            if (!sent)
            {
                _dispatcher.SendMapVoteChange(peer, run.CurrentActIndex, gen, cur.row, cur.col, vote);
            }
            ModLog.Info($"[PartnerBrainController] {peer.Label} (seat {seat}) follows human map vote with first vote: ({target.row},{target.col}).");
            return true;
        }

        MapVote existingVote = mine.Value;
        bool changed = _dispatcher.SendMapVoteChange(peer, run.CurrentActIndex, gen, cur.row, cur.col, vote);
        if (changed)
        {
            ModLog.Info($"[PartnerBrainController] {peer.Label} (seat {seat}) re-follows human map vote: ({existingVote.coord.row},{existingVote.coord.col}) -> ({target.row},{target.col}).");
        }
        // A false result means this exact follow target was already sent and is still in
        // flight. Keep the AI policy from sending a competing map vote in the meantime.
        return true;
    }

    private static bool TryGetMapVote(MapSelectionSynchronizer mapSync, Player player, out MapVote? vote)
    {
        try
        {
            vote = mapSync.GetVote(player);
            return true;
        }
        catch (ArgumentOutOfRangeException)
        {
            vote = null;
            return false;
        }
    }

    private PartnerWait CheckHumanFirstPaceGate(Player seatPlayer)
    {
        // Optional Spire Mentor setting ("Wait for your first play" / "Wait until you end your turn").
        // Both default to false, matching Sts2AiMp's default (no extra gating).
        string? pace = SimMp.AiPartnerPaceOverride;
        bool forEnd = pace != null ? pace == "end-turn" : SpireMentorModConfig.AiPartnerWaitForEndTurn;
        bool forPlay = pace != null ? pace == "first-play" : SpireMentorModConfig.AiPartnerWaitForFirstPlay;
        if (!forEnd && !forPlay)
        {
            return PartnerWait.None;
        }
        if (CombatManager.Instance.DebugOnlyGetState() is not { } combat)
        {
            return PartnerWait.None;
        }
        int turn = combat.RoundNumber;
        if (_paceGoTurn == turn)
        {
            return PartnerWait.None;
        }
        foreach (Player p in combat.Players)
        {
            if (ReferenceEquals(p, seatPlayer) || SimAiPartner.IsPartner(p.NetId) || p.Creature is not { IsAlive: true })
            {
                continue;
            }
            if (CombatManager.Instance.IsPlayerReadyToEndTurn(p))
            {
                continue;
            }
            if (!forEnd && SimCombatHandler.CountCardsPlayedThisTurn(combat, p.Creature).Sum() > 0)
            {
                continue;
            }
            if (_paceLoggedTurn != turn)
            {
                _paceLoggedTurn = turn;
                ModLog.Info($"[PartnerBrainController] Waiting for human {(forEnd ? "end turn" : "first play")} (turn {turn}).");
            }
            return forEnd ? PartnerWait.EndTurn : PartnerWait.FirstPlay;
        }
        return PartnerWait.None;
    }

    private static void SetPartnerWaiting(IVirtualPartnerPeer peer, PartnerWait wait)
    {
        if (peer is SimAiPartner partner)
        {
            partner.Brain.SetWaiting(wait);
        }
    }

    private void MaybeDumpFrame(int seat, byte[] spob)
    {
        string dumpDir = _settings.FrameDumpDir;
        if (string.IsNullOrEmpty(dumpDir))
        {
            return;
        }
        try
        {
            Directory.CreateDirectory(dumpDir);
            int idx = Interlocked.Increment(ref _dumpCounter);
            string path = Path.Combine(dumpDir, $"client_step_{idx:D5}_seat{seat}.spob");
            File.WriteAllBytes(path, spob);
        }
        catch
        {
        }
    }
}
