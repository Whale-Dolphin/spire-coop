// MpAdviceSyncManager.cs -- 4-player Steam P2P advice sync over BaseLib custom messaging.
//
// Host role:
//   - Accepts AdviceSubscribeMessage ONLY from active players in RunState.Players.
//   - Never broadcasts blindly; unicasts compact HostAdviceSnapshotMessage ONLY to
//     subscribed peers via INetHostGameService.SendMessage(wrapper, peerId).
//   - Respects SimConfig.MpShareAdviceMode ("team_all" | "own_seat" | "off").
//
// Client role (zero Python, zero weights, zero GPU):
//   - On RunStarted, sends AdviceSubscribeMessage to Host if MpReceiveHostAdvice is enabled.
//   - Receives HostAdviceSnapshotMessage from Host, populates MpTeamView.Board and feeds
//     SimHud.Instance so all 4 players see live probabilities in the exact same native HUD.

using System;
using System.Collections.Generic;
using System.Linq;
using BaseLib.Abstracts;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Runs;
using SpireCoop.Networking;
using SpireHost.Driver;
using Sts2AiMp.Core.Advisor;
using Sts2AiMp.Core.Coordination;
using Sts2AiMp.Core.Protocol;
using Sts2AiMp.Mod.Encoding;
using Sts2AiMp.Mod.Entry;

namespace SpireMentor;

internal sealed class MpAdviceSyncManager
{
    public static readonly MpAdviceSyncManager Instance = new();

    private readonly AdviceSyncStateMachine _state = new();
    private INetHostGameService? _hookedHost;
    private RunState? _configuredRun;
    private bool _clientSessionActive;
    private SimAdvice? _lastRemoteAdvice;
    private ulong _lastRemoteEpoch;

    public bool HasActiveHostSession => _clientSessionActive;
    public bool HasSubscribers => _state.SubscriberCount > 0;
    public SimAdvice? LastRemoteAdvice => _lastRemoteAdvice;

    public void OnRunStarted(RunState run)
    {
        if (ReferenceEquals(_configuredRun, run))
        {
            return;
        }
        ResetInternal();
        _configuredRun = run;
        _state.ShareMode = AdviceSyncStateMachine.ParseShareMode(SimConfig.Instance.MpShareAdviceMode);

        INetGameService? net = RunManager.Instance?.NetService;
        if (net == null || run.Players.Count <= 1)
        {
            return;
        }

        if (net is INetHostGameService host)
        {
            _hookedHost = host;
            host.ClientDisconnected += OnClientDisconnected;
            ModLog.Info($"[MpAdviceSync] Host P2P sync ready (mode={_state.ShareMode}).");
        }
        else if (net.Type == NetGameType.Client && SimConfig.Instance.MpReceiveHostAdvice)
        {
            int localSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
            var sub = new AdviceSubscribeMessage
            {
                ProtocolVersion = AdviceSyncStateMachine.ProtocolVersion,
                Flags = 1, // subscribed
                ClientSeatHint = (byte)Math.Clamp(localSeat, 0, 15),
                RequestedView = (byte)MpTeamView.CurrentView,
                ClientVersionTag = 1,
            };
            try
            {
                net.SendMessage(new CustomMessageWrapper { Message = sub });
                ModLog.Info($"[MpAdviceSync] Client sent P2P advice subscription to host (seat={localSeat}).");
            }
            catch (Exception ex)
            {
                ModLog.Warn($"[MpAdviceSync] Failed to send client subscription: {ex.Message}");
            }
        }
    }

    public void OnRunEnded() => ResetInternal();

    public void NotifyHostServerState(bool connected, bool globalSupported)
    {
        INetHostGameService? host = _hookedHost;
        if (host == null || _state.SubscriberCount == 0)
        {
            return;
        }
        var msg = new AdviceSessionStateMessage
        {
            ProtocolVersion = AdviceSyncStateMachine.ProtocolVersion,
            Status = (byte)(connected ? AdviceSessionStatus.Active : AdviceSessionStatus.ServerOffline),
            AllowedScope = (byte)_state.ShareMode,
            ModelKind = (byte)(globalSupported ? 2 : 1),
            Reason = connected ? "" : "server_offline",
        };
        foreach (AdviceSubscriber sub in _state.Subscribers.ToArray())
        {
            Unicast(host, sub.PeerId, msg);
        }
    }

    /// <summary>Called on Host after a model reply (combat global frame or partner update).
    /// Unicasts compact snapshots ONLY to verified, subscribed remote human clients.</summary>
    public void PublishFromHost(
        RunState run,
        Decision? decision,
        int[]? keptOrigIndices,
        int[]? rowSeats,
        DecisionReplyMessage? reply,
        ulong epoch,
        bool inCombat,
        bool globalSupported)
    {
        INetHostGameService? host = _hookedHost;
        if (host == null || _state.SubscriberCount == 0)
        {
            return;
        }
        double now = System.Environment.TickCount64 / 1000.0;
        if (!_state.ShouldPublish(epoch, now))
        {
            return;
        }
        uint seq = _state.MarkPublished(epoch, now);
        bool shareTeam = _state.ShareMode == AdviceShareMode.TeamAll;
        bool commOn = reply?.CommUsed == true;

        List<WireTeamMoveEntry> teamMoves = shareTeam ? BuildTeamMovesWire() : new List<WireTeamMoveEntry>();
        List<WirePartnerEntry> partners = shareTeam ? BuildPartnersWire(now) : new List<WirePartnerEntry>();

        foreach (AdviceSubscriber sub in _state.Subscribers.ToArray())
        {
            List<WireOptionEntry> ownOpts = BuildSeatOptionsWire(run, sub.SeatIndex, decision, keptOrigIndices, rowSeats, reply);
            var snap = new HostAdviceSnapshotMessage
            {
                ProtocolVersion = AdviceSyncStateMachine.ProtocolVersion,
                Seq = seq,
                BoardEpoch = epoch,
                Flags = (byte)((inCombat ? 1 : 0) | (globalSupported ? 2 : 0) | (commOn ? 4 : 0)),
                RecipientOptions = ownOpts,
                TeamMoves = teamMoves,
                Partners = partners,
            };
            Unicast(host, sub.PeerId, snap);
        }
    }

    internal void OnSubscribeReceived(AdviceSubscribeMessage msg, ulong senderId)
    {
        try
        {
            INetHostGameService? host = _hookedHost ?? (RunManager.Instance?.NetService as INetHostGameService);
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (host == null || run == null)
            {
                return;
            }
            int verifiedSeat = -1;
            for (int i = 0; i < run.Players.Count; i++)
            {
                if (run.Players[i].NetId == senderId)
                {
                    verifiedSeat = i;
                    break;
                }
            }
            bool subscribed = (msg.Flags & 1) != 0;
            bool serverOnline = SimMpM1Runtime.IsConnected;
            (AdviceSessionStatus status, AdviceShareMode allowed) = _state.HandleSubscribe(
                senderId, verifiedSeat, msg.ProtocolVersion, subscribed, msg.RequestedView, serverOnline);

            var ack = new AdviceSessionStateMessage
            {
                ProtocolVersion = AdviceSyncStateMachine.ProtocolVersion,
                Status = (byte)status,
                AllowedScope = (byte)allowed,
                ModelKind = (byte)(SimMpM1Runtime.Client?.LastHandshake?.GlobalActions == true ? 2 : 1),
                Reason = status == AdviceSessionStatus.Active ? "" : status.ToString(),
            };
            Unicast(host, senderId, ack);
            ModLog.Info($"[MpAdviceSync] Peer {senderId} (seat={verifiedSeat}) sub={subscribed} -> {status} ({allowed}).");
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] OnSubscribeReceived error: {ex.Message}");
        }
    }

    internal void OnSessionStateReceived(AdviceSessionStateMessage msg, ulong senderId)
    {
        try
        {
            if (RunManager.Instance?.NetService?.Type != NetGameType.Client)
            {
                return;
            }
            var status = (AdviceSessionStatus)msg.Status;
            _clientSessionActive = status == AdviceSessionStatus.Active;
            bool globalSupported = msg.ModelKind == 2;
            Callable.From(() =>
            {
                MpTeamView.Board.OnTick(_lastRemoteEpoch, globalSupported);
                SimHud.Instance.SetAdvisorStatus(_clientSessionActive ? SimAdvisorStatus.Connected : SimAdvisorStatus.None);
                SimHud.Instance.EnsureMultiplayerHud();
            }).CallDeferred();
            ModLog.Info($"[MpAdviceSync] Host session state from {senderId}: status={status}, scope={(AdviceShareMode)msg.AllowedScope}, global={globalSupported}.");
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] OnSessionStateReceived error: {ex.Message}");
        }
    }

    internal void OnSnapshotReceived(HostAdviceSnapshotMessage msg, ulong senderId)
    {
        try
        {
            if (RunManager.Instance?.NetService?.Type != NetGameType.Client)
            {
                return;
            }
            if (msg.ProtocolVersion != AdviceSyncStateMachine.ProtocolVersion || !_state.AcceptReceivedSeq(msg.Seq))
            {
                return;
            }
            _clientSessionActive = true;
            _lastRemoteEpoch = msg.BoardEpoch;

            Callable.From(() => ApplySnapshotOnMainThread(msg)).CallDeferred();
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] OnSnapshotReceived error: {ex.Message}");
        }
    }

    private void ApplySnapshotOnMainThread(HostAdviceSnapshotMessage msg)
    {
        try
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null)
            {
                return;
            }
            int localSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
            Player? localPlayer = localSeat >= 0 && localSeat < run.Players.Count ? run.Players[localSeat] : null;
            double now = System.Environment.TickCount64 / 1000.0;

            PartnerIntentBoard board = MpTeamView.Board;
            if (msg.InCombat && !board.InCombat)
            {
                board.OnCombatStarted();
            }
            else if (!msg.InCombat && board.InCombat)
            {
                board.OnCombatEnded();
            }
            board.OnTick(msg.BoardEpoch, msg.GlobalSupported);

            if (msg.TeamMoves.Count > 0)
            {
                var teamMoves = new List<TeamRankedMove>(msg.TeamMoves.Count);
                foreach (WireTeamMoveEntry tm in msg.TeamMoves)
                {
                    teamMoves.Add(new TeamRankedMove(
                        tm.Seat,
                        tm.SeatName,
                        tm.Seat == localSeat,
                        tm.IsAi,
                        tm.Label,
                        AdviceSyncStateMachine.FromPermille(tm.ProbPermille)));
                }
                board.OnTeamMoves(teamMoves, msg.BoardEpoch);
                TeamRankedMove best = teamMoves[0];
                board.OnTeamBest(new TeamBestIntent(best.SeatName, best.Label, best.Prob, msg.BoardEpoch));
            }

            foreach (WirePartnerEntry p in msg.Partners)
            {
                var opts = p.Options.Select(o => new IntentOption(o.Label, AdviceSyncStateMachine.FromPermille(o.ProbPermille), o.IsWait)).ToList();
                var st = (PartnerIntentStatus)p.Status;
                board.OnRemotePartnerSnapshot(
                    p.Seat,
                    p.Name,
                    st,
                    opts,
                    string.IsNullOrEmpty(p.WaitForName) ? null : p.WaitForName,
                    now);
            }

            if (msg.RecipientOptions.Count > 0)
            {
                var advice = new SimAdvice
                {
                    Brain = "instinct",
                    Note = msg.GlobalSupported ? "Host Sync (Global B2)" : "Host Sync (M1)",
                };
                foreach (WireOptionEntry o in msg.RecipientOptions)
                {
                    var opt = new SimAdviceOption
                    {
                        Label = o.Label,
                        Action = o.Action,
                        VisitShare = AdviceSyncStateMachine.FromPermille(o.ProbPermille),
                        IsBest = o.IsBest,
                        CardIndex = o.CardIndex >= 0 ? o.CardIndex : null,
                        TargetIndex = o.TargetIndex >= 0 ? o.TargetIndex : null,
                        AllyIndex = o.AllyIndex >= 0 ? o.AllyIndex : null,
                        Slot = o.Slot >= 0 ? o.Slot : null,
                        Col = o.Col >= 0 ? o.Col : null,
                        Row = o.Row >= 0 ? o.Row : null,
                    };
                    advice.Options.Add(opt);
                    if (o.IsBest && advice.Best == null)
                    {
                        advice.Best = new SimBestAction
                        {
                            Action = o.Action,
                            Label = o.Label,
                            CardIndex = o.CardIndex,
                            TargetIndex = o.TargetIndex,
                            AllyIndex = o.AllyIndex,
                            Slot = o.Slot,
                        };
                    }
                }
                _lastRemoteAdvice = advice;
                SimHud.Instance.ShowAdvice(advice, localPlayer);
            }
            SimHud.Instance.EnsureMultiplayerHud();
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] ApplySnapshotOnMainThread error: {ex.Message}");
        }
    }

    private static List<WireTeamMoveEntry> BuildTeamMovesWire()
    {
        var list = new List<WireTeamMoveEntry>();
        foreach (TeamRankedMove m in MpTeamView.Board.TeamMoves)
        {
            list.Add(new WireTeamMoveEntry
            {
                Seat = (byte)Math.Clamp(m.Seat, 0, 15),
                SeatName = m.SeatName,
                IsAi = m.IsAi,
                Label = m.Label,
                ProbPermille = AdviceSyncStateMachine.ToPermille(m.Prob),
            });
        }
        return list;
    }

    private static List<WirePartnerEntry> BuildPartnersWire(double now)
    {
        var list = new List<WirePartnerEntry>();
        foreach ((int seat, PartnerSeatIntent s) in MpTeamView.Board.Seats)
        {
            PartnerIntentStatus shown = MpTeamView.Board.ShownStatus(s, now);
            var opts = new List<WireOptionEntry>(s.Options.Count);
            for (int i = 0; i < s.Options.Count && i < 4; i++)
            {
                opts.Add(new WireOptionEntry
                {
                    Label = s.Options[i].Label,
                    ProbPermille = AdviceSyncStateMachine.ToPermille(s.Options[i].Prob),
                    IsBest = i == 0,
                    IsWait = s.Options[i].IsWait,
                });
            }
            list.Add(new WirePartnerEntry
            {
                Seat = (byte)Math.Clamp(seat, 0, 15),
                Name = s.Name,
                Status = (byte)shown,
                WaitForName = s.WaitForName ?? "",
                HistoryLine = PartnerIntentText.HistoryLine(s.History, MpTeamView.HistoryN) ?? "",
                Options = opts,
            });
        }
        return list;
    }

    private static List<WireOptionEntry> BuildSeatOptionsWire(
        RunState run,
        int targetSeat,
        Decision? decision,
        int[]? keptOrigIndices,
        int[]? rowSeats,
        DecisionReplyMessage? reply)
    {
        var list = new List<WireOptionEntry>();
        if (decision == null || keptOrigIndices == null || rowSeats == null || reply == null || targetSeat < 0 || targetSeat >= run.Players.Count)
        {
            return list;
        }
        List<IntentRow> own = PartnerIntentRanking.OwnRows(reply.Probs, keptOrigIndices.Length, rowSeats, targetSeat);
        for (int i = 0; i < own.Count && i < 6; i++)
        {
            IntentRow r = own[i];
            if (r.IsWait || r.Row < 0 || r.Row >= keptOrigIndices.Length)
            {
                continue;
            }
            MpM1ActionDescriptor desc = MpM1AdviceMapper.DescribeSeatActions(decision, new[] { keptOrigIndices[r.Row] }, run, targetSeat, null)[0];
            list.Add(new WireOptionEntry
            {
                Label = PartnerIntentText.Label(string.IsNullOrWhiteSpace(desc.Label) ? desc.Verb.ToString() : desc.Label),
                Action = desc.Verb switch
                {
                    MpM1ActionVerb.PlayCard => "play",
                    MpM1ActionVerb.UsePotion => "potion",
                    MpM1ActionVerb.EndTurn => "end_turn",
                    _ => "choose",
                },
                CardIndex = (sbyte)(desc.CardIndex ?? -1),
                TargetIndex = (sbyte)(desc.TargetIndex ?? -1),
                AllyIndex = (sbyte)(desc.AllyIndex ?? -1),
                Slot = (sbyte)(desc.Slot ?? -1),
                Col = (sbyte)(desc.Col ?? -1),
                Row = (sbyte)(desc.Row ?? -1),
                ProbPermille = AdviceSyncStateMachine.ToPermille(r.Prob),
                IsBest = i == 0,
                IsWait = false,
            });
        }
        return list;
    }

    private static void Unicast(INetHostGameService host, ulong peerId, ICustomMessage msg)
    {
        try
        {
            host.SendMessage(new CustomMessageWrapper { Message = msg }, peerId);
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] Unicast to {peerId} failed: {ex.Message}");
        }
    }

    private void OnClientDisconnected(ulong peerId, NetErrorInfo _) =>
        _state.OnPeerDisconnected(peerId);

    private void ResetInternal()
    {
        if (_hookedHost != null)
        {
            try
            {
                _hookedHost.ClientDisconnected -= OnClientDisconnected;
            }
            catch (Exception)
            {
                // ignore teardown errors
            }
            _hookedHost = null;
        }
        _configuredRun = null;
        _clientSessionActive = false;
        _lastRemoteAdvice = null;
        _lastRemoteEpoch = 0;
        _state.Reset();
    }
}
