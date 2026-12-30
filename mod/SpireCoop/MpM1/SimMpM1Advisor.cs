// SimMpM1Advisor.cs -- multiplayer local-player advisor backed exclusively by M1 (:19042).
//
// Rules:
//   - Always sends mode="advisor" over SimMpM1Runtime's shared 127.0.0.1:19042 connection.
//   - NEVER falls back to :9002 single-player graft or MCTS Search; any outage, vocab mismatch,
//     or unmappable UI screen renders an explicit M1 reason on SimHud.
//   - NEVER mutates AI partner state (WaitCoordinator, PartnerChoiceResolver, server CycleBan).
//   - Fair-play comm_mode: uses the exact same fair-play filter as partner queries; degrades
//     gracefully to comm_off when unavailable (e.g. non-host client or server comm_off) and
//     displays active mode ("M1 (comm_on)" / "M1 (comm_off)") in HUD + logs.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Combat;
using Sts2AiMp.Core.Advisor;
using Sts2AiMp.Core.Perspective;
using Sts2AiMp.Core.Protocol;
using Sts2AiMp.Mod.Encoding;
using Sts2AiMp.Mod.Entry;

namespace SpireMentor;

internal sealed class SimMpM1Advisor
{
    public static readonly SimMpM1Advisor Instance = new();

    private long _latestGen;
    private long _inflightGen;
    private bool? _lastLoggedCommUsed;

    public bool IsInflight
    {
        get
        {
            long inflight = Volatile.Read(ref _inflightGen);
            return inflight != 0 && inflight == Volatile.Read(ref _latestGen);
        }
    }

    public void CancelInflight()
    {
        Interlocked.Increment(ref _latestGen);
        Volatile.Write(ref _inflightGen, 0);
    }

    /// <summary>
    /// True when the local player is actively in combat on the player turn, hasn't ended
    /// turn, and both the combat engine and the local seat are settled and ready to act
    /// (used by SimAdvisor's multiplayer combat idle watchdog).
    /// </summary>
    public bool IsLocalCombatReady()
    {
        if (!SimMpM1Runtime.IsReady)
        {
            return false;
        }
        if (MpAdviceSyncManager.Instance.ClientRoute() == MpClientRoute.HostSync)
        {
            return false;
        }
        if (!MpAdviceViews.ShowsMyAdvice(MpTeamView.CurrentView))
        {
            return false;
        }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        CombatManager? cm = CombatManager.Instance;
        RunManager? rm = RunManager.Instance;
        if (run == null || cm == null || rm == null || !cm.IsInProgress || run.CurrentRoom is not CombatRoom)
        {
            return false;
        }
        if (CombatReadiness.Engine(cm, rm, out _) != NotReady.Ready)
        {
            return false;
        }
        int localSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
        if (localSeat < 0 || localSeat >= run.Players.Count)
        {
            return false;
        }
        return CombatReadiness.Seat(cm, rm, run.Players[localSeat], isLocalSeat: true) == NotReady.Ready;
    }

    private static bool IsTransientCombatNotReady(CombatManager cm, RunManager rm, Player localPlayer)
    {
        if (!cm.IsInProgress || cm.IsOverOrEnding || !localPlayer.Creature.IsAlive || cm.IsPlayerReadyToEndTurn(localPlayer))
        {
            return false;
        }
        NotReady engineWhy = CombatReadiness.Engine(cm, rm, out CombatState? state);
        if (engineWhy != NotReady.Ready)
        {
            return engineWhy is NotReady.ExecutorPaused
                or NotReady.ExecutorRunning
                or NotReady.QueueNotEmpty
                || (engineWhy == NotReady.SynchronizerNotPlayPhase
                    && state != null
                    && state.CurrentSide == CombatSide.Player
                    && !cm.EndingPlayerTurnPhaseOne
                    && !cm.EndingPlayerTurnPhaseTwo);
        }
        NotReady seatWhy = CombatReadiness.Seat(cm, rm, localPlayer, isLocalSeat: true);
        return seatWhy is NotReady.PhaseNotPlay
            or NotReady.ExecutingEffect
            or NotReady.ActionsDisabledLocally
            or NotReady.QueuePaused;
    }

    public void RequestAdvice(
        SimScreenDecision? screen,
        long advisorGeneration,
        Action<long, SimScreenDecision?, SimAdvice> onReady)
    {
        long myGen = Interlocked.Increment(ref _latestGen);

        // Single-button UI-only screens (game over, card-select ✓ confirm preview,
        // empty NRewardsScreen with only Proceed left, single-Proceed room/event exits):
        // answer directly so AI autoplay never stalls on Proceed or hands back on a UI
        // confirmation preview when the underlying model state has already moved on.
        if (screen is { Local: true, LocalAdvice: not null } && screen.OptionCount <= 1)
        {
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
            onReady(advisorGeneration, screen, screen.LocalAdvice);
            return;
        }
        if (screen != null && screen.OptionCount == 1 && screen.MendIndex < 0 && screen.AdviceFor != "map_select")
        {
            string onlyLabel = screen.OptionLabels.Count > 0 && !string.IsNullOrWhiteSpace(screen.OptionLabels[0])
                ? screen.OptionLabels[0]
                : "Proceed";
            var singleAdvice = new SimAdvice
            {
                Brain = "instinct",
                Note = onlyLabel,
                Best = new SimBestAction { Action = "choose", Index = 0, Label = onlyLabel },
                Options = { new SimAdviceOption { Label = onlyLabel, Action = "choose", Index = 0, VisitShare = 1.0, IsBest = true } },
            };
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
            onReady(advisorGeneration, screen, singleAdvice);
            return;
        }

        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run != null)
        {
            MpAdviceSyncManager.Instance.OnRunStarted(run);
        }

        // Co-op client: the host's session, when active, is the only source (P0-5: no
        // local inference fighting it). A host without SpireCoop is never messaged; the
        // client then uses its own 127.0.0.1:19042 (comm_off) when that is running.
        MpClientRoute route = MpAdviceSyncManager.Instance.ClientRoute();
        if (route == MpClientRoute.HostSync)
        {
            AdviceScreenKind kind = AdviceScreenKinds.FromAdviceFor(screen?.AdviceFor, CombatManager.Instance.IsInProgress);
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
            onReady(advisorGeneration, screen, MpAdviceSyncManager.Instance.RemoteAdviceFor(kind));
            return;
        }
        if (MpAdviceSyncManager.Instance.ClientNoteFor(route, SimMpM1Runtime.IsReady) is { } clientNote)
        {
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.None);
            onReady(advisorGeneration, screen, MpM1AdviceMapper.Unavailable(clientNote));
            return;
        }

        if (!SimMpM1Runtime.IsReady)
        {
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.None);
            string reason = SimMpM1Runtime.DescribeUnavailableReason();
            onReady(advisorGeneration, screen, MpM1AdviceMapper.Unavailable(reason));
            return;
        }

        ClientObsEncoder? encoder = SimMpM1Runtime.Encoder;
        ClientDecisionBuilder? localBuilder = SimMpM1Runtime.LocalAdvisorBuilder;
        InferenceClient? client = SimMpM1Runtime.Client;
        if (run == null || encoder == null || localBuilder == null || client == null || run.Players.Count == 0)
        {
            return;
        }

        SimMpM1Runtime.EnsureRunConfigured(run);
        SimMpM1Runtime.LocalPromptTracker?.SyncLiveRoomState(run);

        int localSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
        if (localSeat < 0 || localSeat >= run.Players.Count)
        {
            onReady(advisorGeneration, screen, MpM1AdviceMapper.Unavailable("无法识别本地玩家座位"));
            return;
        }

        // Advice view "AI only" (a run with AI teammates): my own coach stays quiet.
        MpAdviceView view = MpTeamView.CurrentView;
        if (!MpAdviceViews.ShowsMyAdvice(view))
        {
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
            SimHud.Instance.ClearAdvice();
            return;
        }

        // Outside combat, every local action executes against a live UI screen
        // (SimScreenDecision). When no screen is open (e.g. chest animation, RPS
        // tiebreak, room transition), do not query BuildForSeat.
        if (screen == null && !CombatManager.Instance.IsInProgress)
        {
            return;
        }

        Player localPlayer = run.Players[localSeat];
        Decision? decision;
        try
        {
            decision = ClientDecisionBuilder.RunWithSeatContext(
                localPlayer,
                () => screen?.AdviceFor == "map_select"
                    ? localBuilder.BuildMapDecision(encoder.RunContext, RunManager.Instance, run, localSeat, localPlayer)
                    : localBuilder.BuildForSeat(encoder.RunContext, localSeat, localSeat));
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[SimMpM1Advisor] BuildForSeat failed: {ex.Message}");
            onReady(advisorGeneration, screen, MpM1AdviceMapper.Unavailable($"编码失败: {ex.Message}"));
            return;
        }

        if ((decision == null || decision.Actions.Count == 0) && screen?.AdviceFor == "map_select" && screen.OptionCount == 1)
        {
            string onlyLabel = screen.OptionLabels.Count > 0 && !string.IsNullOrWhiteSpace(screen.OptionLabels[0])
                ? screen.OptionLabels[0]
                : "Map node";
            var singleMap = new SimAdvice
            {
                Brain = "instinct",
                Note = onlyLabel,
                Best = new SimBestAction { Action = "choose", Index = 0, Label = onlyLabel },
                Options = { new SimAdviceOption { Label = onlyLabel, Action = "choose", Index = 0, VisitShare = 1.0, IsBest = true } },
            };
            SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
            onReady(advisorGeneration, screen, singleMap);
            return;
        }

        if (decision == null || decision.Actions.Count == 0)
        {
            // No actionable decision yet (e.g. enemy turn, mid-animation, or waiting on teammates).
            // Only show an explicit unsupported note when a live non-local decision screen is visible.
            if (screen != null && !screen.Local)
            {
                SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
                onReady(advisorGeneration, screen, MpM1AdviceMapper.Unavailable($"此界面暂不支持 ({screen.ScreenName})"));
            }
            else if (screen == null
                     && CombatManager.Instance.IsInProgress
                     && RunManager.Instance is { } rm
                     && IsTransientCombatNotReady(CombatManager.Instance, rm, localPlayer))
            {
                // Transiently blocked (e.g., teammate card/end-turn animation still running):
                // retry shortly instead of silently dropping advice and stalling F7 autoplay.
                SimAdvisor.Instance.ScheduleMpCombatRetry(advisorGeneration);
            }
            return;
        }

        // Mirror SpireHost RunDriver.AutoGold: training always auto-claims GoldReward (unless a
        // gold-modifying relic like Bowler Hat is also on the screen), so the neural policy has
        // never seen GoldReward as an option. Claim gold deterministically before querying the model.
        int autoGoldIdx = ClientDecisionBuilder.FindAutoGoldActionIndex(decision);
        if (autoGoldIdx >= 0)
        {
            List<MpM1ActionDescriptor> goldDesc = MpM1AdviceMapper.DescribeSeatActions(
                decision, new[] { autoGoldIdx }, run, localSeat, screen);
            if (goldDesc.Count == 1 && goldDesc[0].ScreenIndex is int goldUiIdx)
            {
                string goldLabel = string.IsNullOrWhiteSpace(goldDesc[0].Label) ? "Gold" : goldDesc[0].Label;
                var autoGoldAdvice = new SimAdvice
                {
                    Brain = "instinct",
                    Note = goldLabel,
                    Best = new SimBestAction { Action = "choose", Index = goldUiIdx, Label = goldLabel },
                    Options = { new SimAdviceOption { Label = goldLabel, Action = "choose", Index = goldUiIdx, VisitShare = 1.0, IsBest = true } },
                };
                SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
                onReady(advisorGeneration, screen, autoGoldAdvice);
                return;
            }
        }

        byte[] rawSpob;
        try
        {
            rawSpob = ClientDecisionBuilder.RunWithSeatContext(
                localPlayer,
                () => encoder.Encode(decision, SimMpM1Runtime.EpisodeId));
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[SimMpM1Advisor] SPOB encode failed: {ex.Message}");
            onReady(advisorGeneration, screen, MpM1AdviceMapper.Unavailable($"SPOB 编码失败: {ex.Message}"));
            return;
        }

        // In "AI + me" and "everyone" views against a team model, ask with the global
        // action table in combat so my probabilities match the AI teammates' team-wide
        // scale (and hit the server's board_epoch cache) and fill the Global panel.
        bool teamView = MpAdviceViews.ShowsTeam(view);
        bool wantGlobalScale = view is MpAdviceView.AiAndMe or MpAdviceView.All || MpAdviceSyncManager.Instance.HasSubscribers;
        bool globalFrame = wantGlobalScale
            && client.LastHandshake?.GlobalActions == true
            && CombatManager.Instance.IsInProgress
            && decision.Kind == DecisionKind.Combat;
        byte[] seatSpob;
        int[] keptOrigIndices;
        int[]? rowSeats = null;
        if (globalFrame)
        {
            seatSpob = SeatPerspectiveFilter.GlobalSpobForSeat(rawSpob, localSeat, out int[] seats);
            rowSeats = seats;
            keptOrigIndices = Array.IndexOf(seats, localSeat) >= 0
                ? System.Linq.Enumerable.Range(0, seats.Length).ToArray()
                : Array.Empty<int>();
        }
        else
        {
            seatSpob = SeatPerspectiveFilter.FilterSpobActionsForSeat(rawSpob, localSeat, out keptOrigIndices);
        }
        if (keptOrigIndices.Length == 0)
        {
            if (screen != null && !screen.Local)
            {
                onReady(advisorGeneration, screen, MpM1AdviceMapper.Unavailable("本地座位当前无合法动作"));
            }
            return;
        }

        List<MpM1ActionDescriptor> descriptors = MpM1AdviceMapper.DescribeSeatActions(
            decision, keptOrigIndices, run, localSeat, screen);

        bool isHost = RunManager.Instance?.NetService?.Type == NetGameType.Host;
        bool effectiveCommMode = SimMpM1Runtime.Settings.CommMode
            && isHost
            && (client.LastHandshake?.SupportsComm == true);
        List<TeammateCommEntry> comm = localBuilder.CollectTeammateComm(localSeat, effectiveCommMode);
        if (effectiveCommMode && !isHost)
        {
            effectiveCommMode = false;
        }

        ulong epoch = SimMpM1Runtime.Controller?.WaitCoordinator?.BoardEpoch ?? 0UL;
        bool[]? waitingRel = SimMpM1Runtime.Controller?.WaitCoordinator?.GetWaitingRelSeats(localSeat);

        var meta = new DecisionRequestMeta
        {
            Seat = localSeat,
            NSeats = run.Players.Count,
            Mode = "advisor",
            AllowWait = false,
            CommMode = effectiveCommMode,
            BoardEpoch = epoch,
            TeammateComm = comm,
            WaitingRelSeats = waitingRel,
            GlobalActions = globalFrame,
            HumanSeats = globalFrame
                ? System.Linq.Enumerable.Range(0, run.Players.Count).Where(s => !SimAiPartner.IsPartner(run.Players[s].NetId)).ToArray()
                : null,
        };
        // In a team view, only note when the server cannot supply global team rankings.
        string? teamNote = !teamView ? null
            : client.LastHandshake?.GlobalActions != true ? L10n.T("Team view needs a team model; showing your seat only.")
            : null;
        TeamFrame? team = globalFrame ? new TeamFrame(run, decision, keptOrigIndices, rowSeats!, localSeat, epoch) : null;

        Volatile.Write(ref _inflightGen, myGen);
        SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Thinking);
        _ = SendQueryAsync(client, meta, seatSpob, descriptors, myGen, advisorGeneration, screen, onReady, team, teamNote);
        CommunityRecorder.Bind(meta, decision, keptOrigIndices);
    }

    /// <summary>What the main thread needs to label a global advisor reply's rows.</summary>
    private sealed record TeamFrame(RunState Run, Decision Decision, int[] KeptOrigIndices, int[] RowSeats, int LocalSeat, ulong Epoch);

    /// <summary>The human teammates' rows and the team best of a global reply,
    /// into the team panel (SimPartnerIntentPanel). Main thread; never throws.</summary>
    private static void RecordTeam(TeamFrame t, DecisionReplyMessage reply)
    {
        try
        {
            if (!MpTeamView.Board.InCombat)
            {
                MpTeamView.Board.OnCombatStarted();
            }
            MpTeamView.Board.OnTick(t.Epoch, globalSupported: true);
            MpM1AdviceMapper.RecordTeamView(MpTeamView.Board, t.Run, t.Decision, t.KeptOrigIndices, t.RowSeats,
                reply.Probs, t.Epoch, t.LocalSeat, s => SimAiPartner.IsPartner(t.Run.Players[s].NetId));
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[SimMpM1Advisor] team view skipped: {ex.Message}");
        }
    }

    private async Task SendQueryAsync(
        InferenceClient client,
        DecisionRequestMeta meta,
        byte[] seatSpob,
        List<MpM1ActionDescriptor> descriptors,
        long myGen,
        long advisorGeneration,
        SimScreenDecision? screen,
        Action<long, SimScreenDecision?, SimAdvice> onReady,
        TeamFrame? team,
        string? teamNote)
    {
        try
        {
            DecisionReplyMessage reply = await client
                .RequestDecisionAsync(
                    meta,
                    seatSpob,
                    TimeSpan.FromMilliseconds(SimMpM1Runtime.Settings.InferenceTimeoutMs),
                    CancellationToken.None)
                .ConfigureAwait(false);

            if (reply.CommUsed != _lastLoggedCommUsed)
            {
                _lastLoggedCommUsed = reply.CommUsed;
                ModLog.Info($"[SimMpM1Advisor] Local advisor comm mode: {(reply.CommUsed ? "comm_on" : "comm_off")} (seat={meta.Seat})");
            }

            SimAdvice advice = MpM1AdviceMapper.MapReply(reply, descriptors);
            if (teamNote != null)
            {
                advice.TeamLines.Add(teamNote);
            }
            Callable.From(() =>
            {
                if (Volatile.Read(ref _inflightGen) == myGen)
                {
                    Volatile.Write(ref _inflightGen, 0);
                }
                if (myGen != Volatile.Read(ref _latestGen))
                {
                    return;
                }
                if (team != null)
                {
                    RecordTeam(team, reply);
                    if (RunManager.Instance?.NetService?.Type == NetGameType.Host)
                    {
                        // The host's own global frame already scores every friend's rows.
                        MpAdviceSyncManager.Instance.PublishGlobalFrame(
                            team.Run, team.Decision, team.KeptOrigIndices, team.RowSeats, reply, team.Epoch,
                            CombatManager.Instance.IsInProgress);
                    }
                }
                SimHud.Instance.SetAdvisorStatus(SimAdvisorStatus.Connected);
                onReady(advisorGeneration, screen, advice);
            }).CallDeferred();
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[SimMpM1Advisor] M1 advisor query failed: {ex.Message}");
            SimAdvice errAdvice = MpM1AdviceMapper.Unavailable(ex.Message);
            Callable.From(() =>
            {
                if (Volatile.Read(ref _inflightGen) == myGen)
                {
                    Volatile.Write(ref _inflightGen, 0);
                }
                if (myGen != Volatile.Read(ref _latestGen))
                {
                    return;
                }
                SimHud.Instance.SetAdvisorStatus(SimMpM1Runtime.IsConnected ? SimAdvisorStatus.Connected : SimAdvisorStatus.None);
                onReady(advisorGeneration, screen, errAdvice);
            }).CallDeferred();
        }
    }
}
