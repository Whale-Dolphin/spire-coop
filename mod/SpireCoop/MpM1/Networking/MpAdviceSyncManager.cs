// MpAdviceSyncManager.cs -- 4-player Steam P2P advice sync over BaseLib custom messaging.
//
// Host role:
//   - Accepts AdviceSubscribeMessage / AdvicePullRequestMessage ONLY from players of its
//     RunState (seat verified by senderId); replies to a subscription even without a run
//     (ServerOffline + "not_in_run") so the client keeps retrying instead of hanging.
//   - Keeps subscriptions across its own RunState swap (BeginHostSession), with a fresh
//     random HostSessionId + Seq per session.
//   - HostSeatAdvisor computes each friend's advice independently of the host's own
//     HUD; snapshots are unicast to subscribers only, debounced with a trailing flush.
//   - Tells subscribers when its inference server goes offline / comes back.
//
// Client role (zero Python, zero weights, zero GPU):
//   - Subscribes only when the host's handshake listed SpireCoop (HostModPresence);
//     otherwise sends NOTHING and falls back to its own 127.0.0.1:19042 if running.
//   - Retries an unanswered subscribe at 2 s / 4 s / 8 s (5 sends), re-subscribes when
//     an active session goes silent, re-sends on view / HUD changes, pulls on screen change.
//   - Accepts packets from the host's net id only, drops invalid / stale ones
//     (HostSessionId + Seq), and renders through SimAdvisor (F8, Coach / Hints and the
//     Shift+F4 view all apply) only when the snapshot is for the screen it shows.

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

/// <summary>How a co-op client gets its advice right now.</summary>
internal enum MpClientRoute
{
    /// <summary>Not a client of a co-op run (host, solo, or no run).</summary>
    NotClient,
    /// <summary>The host's session is active: show the host's advice only (no local inference).</summary>
    HostSync,
    /// <summary>Subscribing to a SpireCoop host, no active session yet.</summary>
    HostPending,
    /// <summary>The host runs SpireCoop but refused or stopped (disabled / protocol / gave up).</summary>
    HostUnavailable,
    /// <summary>The host has no SpireCoop (or its mod list is unknown): never send it anything.</summary>
    HostWithoutMod,
    /// <summary>mp_receive_host_advice is off.</summary>
    ReceiveOff,
}

internal sealed class MpAdviceSyncManager
{
    public static readonly MpAdviceSyncManager Instance = new();

    private sealed record SeatAdvice(List<WireOptionEntry> Options, ulong Epoch, AdviceScreenKind Kind, bool Unsupported, bool CommOn);

    private readonly AdviceSyncStateMachine _state = new();
    private readonly AdviceClientSubscription _client = new();
    private readonly Random _rng = new();
    private readonly HostSeatAdvisor _seatAdvisor;
    private readonly Dictionary<int, SeatAdvice> _seatAdvice = new();

    private INetHostGameService? _hookedHost;
    private RunState? _configuredRun;
    private bool? _notifiedServerOnline;
    private bool _globalSupported;

    // Client state.
    private AdviceSnapshotWire? _lastSnapshot;
    private SimAdvice? _lastRemoteAdvice;
    private object? _clientRoom;
    private bool _clientInCombat;
    private bool _clientEndedTurn;
    private AdviceScreenKind _clientScreen = AdviceScreenKind.None;
    private double _lastPullAt = -100;
    private bool _wantSubscribed;
    private bool _hostAbsentLogged;
    private byte _sentView = byte.MaxValue;
    private readonly Dictionary<int, AdviceScreenKind> _seatScreen = new();

    private MpAdviceSyncManager() => _seatAdvisor = new HostSeatAdvisor(this);

    private static double Now => System.Environment.TickCount64 / 1000.0;

    public bool HasSubscribers => _state.SubscriberCount > 0;

    /// <summary>P0-5: a client whose host session is active shows the host's advice only.</summary>
    public bool IsRemoteAuthoritative => Route() == MpClientRoute.HostSync;

    /// <summary>The advice on screen came from the host: F6 / F7 / Shift+F7 are refused.</summary>
    public bool IsShowingHostSync => Route() == MpClientRoute.HostSync;

    internal IEnumerable<int> SubscribedSeats() => _state.Subscribers.Select(s => s.SeatIndex);

    // =====================================================================
    //  Lifecycle (both roles)
    // =====================================================================

    /// <summary>Main thread, every runtime tick (also while the local server is offline).</summary>
    public void TickMainThread()
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null)
        {
            return;
        }
        OnRunStarted(run);
        INetGameService? net = RunManager.Instance?.NetService;
        if (net is INetHostGameService)
        {
            TickHost(run);
        }
        else if (net?.Type == NetGameType.Client)
        {
            TickClient(run, net);
        }
    }

    public void OnRunStarted(RunState run)
    {
        if (ReferenceEquals(_configuredRun, run))
        {
            return;
        }
        _configuredRun = run;
        _state.ShareMode = AdviceSyncStateMachine.ParseShareMode(SpireMentorModConfig.MpShareAdviceModeKey);
        INetGameService? net = RunManager.Instance?.NetService;
        if (net is INetHostGameService host)
        {
            HookHost(host);
            _seatAdvice.Clear();
            _seatScreen.Clear();
            _seatAdvisor.Reset();
            _notifiedServerOnline = null;
            _state.BeginHostSession(AdviceSyncStateMachine.NewSessionId(_rng), peer => SeatOf(run, peer));
            ModLog.Info($"[MpAdviceSync] Host session {_state.HostSessionId:x8} (mode={_state.ShareMode}, kept {_state.SubscriberCount} subscriber(s)).");
            // Kept subscribers learn the new session id (and current server state) now.
            NotifyHostServerState(SimMpM1Runtime.IsConnected, SimMpM1Runtime.Client?.LastHandshake?.GlobalActions == true, force: true);
        }
        else if (net?.Type == NetGameType.Client)
        {
            ClearRemoteAdvice();
            _clientRoom = run.CurrentRoom;
            _clientInCombat = CombatManager.Instance.IsInProgress;
            _clientEndedTurn = false;
            // TickClient (re)starts the subscription for this run (a reload / continue swaps it).
            _client.Stop();
            _wantSubscribed = false;
            _hostAbsentLogged = false;
        }
    }

    public void OnRunEnded()
    {
        UnhookHost();
        _configuredRun = null;
        _seatAdvice.Clear();
        _seatAdvisor.Reset();
        _client.Stop();
        _wantSubscribed = false;
        ClearRemoteAdvice();
        _state.Reset();
    }

    // =====================================================================
    //  Host role
    // =====================================================================

    private void HookHost(INetHostGameService host)
    {
        if (ReferenceEquals(_hookedHost, host))
        {
            return;
        }
        UnhookHost();
        _hookedHost = host;
        host.ClientDisconnected += OnClientDisconnected;
    }

    private void UnhookHost()
    {
        if (_hookedHost == null)
        {
            return;
        }
        try
        {
            _hookedHost.ClientDisconnected -= OnClientDisconnected;
        }
        catch (Exception)
        {
            // teardown
        }
        _hookedHost = null;
    }

    private void OnClientDisconnected(ulong peerId, NetErrorInfo _) => _state.OnPeerDisconnected(peerId);

    private void TickHost(RunState run)
    {
        _state.ShareMode = AdviceSyncStateMachine.ParseShareMode(SpireMentorModConfig.MpShareAdviceModeKey);
        bool online = SimMpM1Runtime.IsConnected;
        if (_notifiedServerOnline != online)
        {
            NotifyHostServerState(online, SimMpM1Runtime.Client?.LastHandshake?.GlobalActions == true);
        }
        if (_state.SubscriberCount == 0)
        {
            return;
        }
        double now = Now;
        _seatAdvisor.Tick(run, now);
        if (_state.PollTrailingFlush(now))
        {
            Publish(run, CurrentEpoch(), now);
        }
    }

    private static ulong CurrentEpoch() => SimMpM1Runtime.Controller?.WaitCoordinator?.BoardEpoch ?? 0UL;

    public void NotifyHostServerState(bool connected, bool globalSupported, bool force = false)
    {
        _globalSupported = globalSupported && connected;
        if (!force && _notifiedServerOnline == connected)
        {
            return;
        }
        _notifiedServerOnline = connected;
        INetHostGameService? host = _hookedHost;
        if (host == null || _state.SubscriberCount == 0)
        {
            return;
        }
        AdviceSessionStateWire wire = SessionState(
            connected ? AdviceSessionStatus.Active : AdviceSessionStatus.ServerOffline,
            _state.ShareMode,
            connected ? "" : AdviceSyncReasons.ServerOffline);
        foreach (AdviceSubscriber sub in _state.Subscribers.ToArray())
        {
            Unicast(host, sub.PeerId, new AdviceSessionStateMessage { Wire = wire });
        }
        ModLog.Info($"[MpAdviceSync] Told {_state.SubscriberCount} subscriber(s): server {(connected ? "online" : "offline")}.");
    }

    private AdviceSessionStateWire SessionState(AdviceSessionStatus status, AdviceShareMode scope, string reason) => new()
    {
        ProtocolVersion = AdviceSyncStateMachine.ProtocolVersion,
        HostSessionId = _state.HostSessionId,
        Status = (byte)status,
        AllowedScope = (byte)scope,
        ModelKind = (byte)(SimMpM1Runtime.Client?.LastHandshake?.GlobalActions == true ? 2 : 1),
        Reason = reason,
    };

    /// <summary>Host: a global (team-model) reply scores every seat's rows; record each
    /// subscribed seat's rows and publish. Callers: the host's own advisor query and
    /// HostSeatAdvisor's global frame.</summary>
    public void PublishGlobalFrame(RunState run, Decision decision, int[] keptOrigIndices, int[] rowSeats,
        DecisionReplyMessage reply, ulong epoch, bool inCombat)
    {
        if (_hookedHost == null || _state.SubscriberCount == 0)
        {
            return;
        }
        foreach (int seat in SubscribedSeats().Distinct())
        {
            if (seat < 0 || seat >= run.Players.Count)
            {
                continue;
            }
            List<WireOptionEntry> opts = BuildSeatOptionsWire(run, seat, decision, keptOrigIndices, rowSeats, reply);
            _seatAdvice[seat] = new SeatAdvice(opts, epoch, inCombat ? AdviceScreenKind.Combat : (AdviceScreenKind)(byte)decision.Kind, false, reply.CommUsed);
        }
        RequestPublish(run, epoch);
    }

    /// <summary>Host: one seat's advice (HostSeatAdvisor's per-seat query).</summary>
    public void RecordSeatAdvice(int seat, List<WireOptionEntry> options, ulong epoch, AdviceScreenKind kind, bool unsupported, bool commOn)
    {
        _seatAdvice[seat] = new SeatAdvice(options, epoch, kind, unsupported, commOn);
        if (_configuredRun != null)
        {
            RequestPublish(_configuredRun, epoch);
        }
    }

    /// <summary>Host: the AI partners' intents changed (PartnerBrainController).</summary>
    public void OnPartnersChanged(RunState run, ulong epoch) => RequestPublish(run, epoch);

    private void RequestPublish(RunState run, ulong epoch)
    {
        double now = Now;
        if (_state.ShouldPublish(epoch, now))
        {
            Publish(run, epoch, now);
        }
    }

    private void Publish(RunState run, ulong epoch, double now)
    {
        INetHostGameService? host = _hookedHost;
        if (host == null || _state.SubscriberCount == 0)
        {
            return;
        }
        uint seq = _state.MarkPublished(epoch, now);
        bool shareTeam = _state.ShareMode == AdviceShareMode.TeamAll;
        bool inCombat = CombatManager.Instance.IsInProgress;
        List<WireTeamMoveEntry> teamMoves = shareTeam && inCombat ? BuildTeamMovesWire() : new List<WireTeamMoveEntry>();
        List<WirePartnerEntry> partners = shareTeam ? BuildPartnersWire(now) : new List<WirePartnerEntry>();
        (byte votedMask, bool voteOpen) = VoteState(run);

        foreach (AdviceSubscriber sub in _state.Subscribers.ToArray())
        {
            var view = (MpAdviceView)Math.Min(sub.RequestedView, (byte)MpAdviceView.All);
            _seatAdvice.TryGetValue(sub.SeatIndex, out SeatAdvice? own);
            bool commOn = own?.CommOn == true;
            byte flags = (byte)((inCombat ? AdviceSnapshotWire.FlagInCombat : 0)
                                | (_globalSupported ? AdviceSnapshotWire.FlagGlobalSupported : 0)
                                | (commOn ? AdviceSnapshotWire.FlagCommOn : 0)
                                | (own?.Unsupported == true ? AdviceSnapshotWire.FlagUnsupported : 0)
                                | (voteOpen ? AdviceSnapshotWire.FlagVoteOpen : 0));
            var wire = new AdviceSnapshotWire
            {
                ProtocolVersion = AdviceSyncStateMachine.ProtocolVersion,
                HostSessionId = _state.HostSessionId,
                Seq = seq,
                BoardEpoch = epoch,
                Flags = flags,
                // Unsupported: name the friend's own screen (from its pull) so its HUD
                // can say "only on your screen" instead of waiting forever.
                ScreenKind = (byte)(own == null ? AdviceScreenKind.None
                    : own.Unsupported && _seatScreen.TryGetValue(sub.SeatIndex, out AdviceScreenKind theirs) ? theirs
                    : own.Kind),
                VotedMask = votedMask,
                RecipientOptions = own != null && MpAdviceViews.ShowsMyAdvice(view) ? own.Options : new List<WireOptionEntry>(),
                // The team ranking only shows in the "everyone" view; AI partners always go
                // along (a friend's view choices depend on knowing the run has AI teammates).
                TeamMoves = MpAdviceViews.ShowsTeam(view) ? teamMoves : new List<WireTeamMoveEntry>(),
                Partners = partners,
            };
            Unicast(host, sub.PeerId, new HostAdviceSnapshotMessage { Wire = wire });
        }
    }

    private static (byte Mask, bool Open) VoteState(RunState run)
    {
        byte mask = 0;
        for (int s = 0; s < run.Players.Count && s < AdviceSyncCodec.MaxSeats; s++)
        {
            Player p = run.Players[s];
            if (SimMp.HasVotedOnMap(p) || SimMp.HasVotedOnEvent(p) || SimMp.HasVotedOnTreasure(p))
            {
                mask |= (byte)(1 << s);
            }
        }
        bool open = MpTeamView.Board.Seats.Any(kv => kv.Value.Status == PartnerIntentStatus.Held && kv.Value.Hold == PartnerHold.HumanVotes);
        return (mask, open);
    }

    internal void OnSubscribeReceived(AdviceSubscribeMessage msg, ulong senderId)
    {
        try
        {
            INetHostGameService? host = _hookedHost ?? (RunManager.Instance?.NetService as INetHostGameService);
            if (host == null || !msg.Valid)
            {
                return;
            }
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null)
            {
                // No run to verify the seat against yet: answer so the client retries.
                Unicast(host, senderId, new AdviceSessionStateMessage
                {
                    Wire = SessionState(AdviceSessionStatus.ServerOffline, _state.ShareMode, AdviceSyncReasons.NotInRun),
                });
                return;
            }
            OnRunStarted(run);
            int verifiedSeat = SeatOf(run, senderId);
            bool serverOnline = SimMpM1Runtime.IsConnected;
            (AdviceSessionStatus status, AdviceShareMode allowed) = _state.HandleSubscribe(
                senderId, verifiedSeat, msg.Wire.ProtocolVersion, msg.Wire.Subscribed, msg.Wire.RequestedView, serverOnline);
            string reason = status switch
            {
                AdviceSessionStatus.Active => "",
                AdviceSessionStatus.ServerOffline => AdviceSyncReasons.ServerOffline,
                _ => status.ToString(),
            };
            Unicast(host, senderId, new AdviceSessionStateMessage { Wire = SessionState(status, allowed, reason) });
            ModLog.Info($"[MpAdviceSync] Peer {senderId} (seat={verifiedSeat}) sub={msg.Wire.Subscribed} view={msg.Wire.RequestedView} -> {status} ({allowed}).");
            if (status == AdviceSessionStatus.Active)
            {
                _seatAdvisor.RequestRefresh();
                Publish(run, CurrentEpoch(), Now);
            }
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] OnSubscribeReceived error: {ex.Message}");
        }
    }

    internal void OnPullRequestReceived(AdvicePullRequestMessage msg, ulong senderId)
    {
        try
        {
            if (_hookedHost == null || !msg.Valid || msg.Wire.ProtocolVersion != AdviceSyncStateMachine.ProtocolVersion)
            {
                return;
            }
            // Only a subscribed player of this run, at most every 0.5 s.
            if (!_state.AllowPull(senderId, Now) || !_state.TryGetSubscriber(senderId, out AdviceSubscriber sub))
            {
                return;
            }
            _seatScreen[sub.SeatIndex] = (AdviceScreenKind)msg.Wire.ScreenKind;
            _seatAdvisor.RequestRefresh();
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] OnPullRequestReceived error: {ex.Message}");
        }
    }

    // =====================================================================
    //  Client role
    // =====================================================================

    private MpClientRoute Route()
    {
        INetGameService? net = RunManager.Instance?.NetService;
        if (net?.Type != NetGameType.Client || _configuredRun == null)
        {
            return MpClientRoute.NotClient;
        }
        if (!SpireMentorModConfig.MpReceiveHostAdvice)
        {
            return MpClientRoute.ReceiveOff;
        }
        if (HostModPresence.StateFor(net) != HostModState.Present)
        {
            return MpClientRoute.HostWithoutMod;
        }
        return _client.Phase switch
        {
            AdviceClientPhase.Active => MpClientRoute.HostSync,
            AdviceClientPhase.Rejected => MpClientRoute.HostUnavailable,
            AdviceClientPhase.Pending when _client.GaveUp(Now) => MpClientRoute.HostUnavailable,
            _ => MpClientRoute.HostPending,
        };
    }

    public MpClientRoute ClientRoute() => Route();

    /// <summary>Whether this client wants the host's snapshots right now.</summary>
    private static bool WantsSubscription() =>
        SpireMentorModConfig.MpReceiveHostAdvice && SimRuntime.Mode == SimMode.Advisor && SpireMentorModConfig.ShowHud;

    private void TickClient(RunState run, INetGameService net)
    {
        double now = Now;
        TrackLocalBoundaries(run);
        HostModState hostMod = HostModPresence.StateFor(net);
        if (hostMod != HostModState.Present)
        {
            if (!_hostAbsentLogged)
            {
                _hostAbsentLogged = true;
                ModLog.Info($"[MpAdviceSync] Host mod list: {hostMod} ({HostModPresence.SummaryFor(net)}); no SpireCoop messages are sent to this host.");
            }
            return;
        }

        bool want = WantsSubscription();
        if (!want)
        {
            if (_wantSubscribed)
            {
                SendSubscribe(net, run, subscribed: false);
                _client.Stop();
                ClearRemoteAdvice();
                _wantSubscribed = false;
            }
            return;
        }
        if (!_wantSubscribed || _client.Phase == AdviceClientPhase.Idle)
        {
            _client.Start(now);
            _wantSubscribed = true;
        }
        else if ((byte)MpTeamView.CurrentView != _sentView && _client.Phase == AdviceClientPhase.Active)
        {
            // Shift+F4: the host filters what it sends by our view.
            SendSubscribe(net, run, subscribed: true);
        }
        if (_client.ShouldSend(now))
        {
            SendSubscribe(net, run, subscribed: true);
            _client.OnSent(now);
        }
    }

    /// <summary>Room change, combat start / end and our own end turn make the shown
    /// host advice stale at once: clear it and ask for the new state.</summary>
    private void TrackLocalBoundaries(RunState run)
    {
        bool inCombat = CombatManager.Instance.IsInProgress;
        bool endedTurn = false;
        int localSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
        if (inCombat && localSeat >= 0 && localSeat < run.Players.Count)
        {
            try
            {
                endedTurn = CombatManager.Instance.IsPlayerReadyToEndTurn(run.Players[localSeat]);
            }
            catch (Exception)
            {
                endedTurn = false;
            }
        }
        bool roomChanged = !ReferenceEquals(run.CurrentRoom, _clientRoom);
        bool combatChanged = inCombat != _clientInCombat;
        bool turnEnded = endedTurn && !_clientEndedTurn;
        _clientRoom = run.CurrentRoom;
        _clientInCombat = inCombat;
        _clientEndedTurn = endedTurn;
        if ((roomChanged || combatChanged || turnEnded) && Route() == MpClientRoute.HostSync)
        {
            // The board is ours to keep only while the host feeds it (P0-5); on the
            // local fallback the local controller owns these boundaries.
            if (combatChanged)
            {
                if (inCombat)
                {
                    MpTeamView.Board.OnCombatStarted();
                }
                else
                {
                    MpTeamView.Board.OnCombatEnded();
                }
            }
            ClearRemoteAdvice();
            SendPull(force: true);
        }
    }

    private void SendSubscribe(INetGameService net, RunState run, bool subscribed)
    {
        if (HostModPresence.StateFor(net) != HostModState.Present)
        {
            return;
        }
        int localSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
        var wire = new AdviceSubscribeWire
        {
            ProtocolVersion = AdviceSyncStateMachine.ProtocolVersion,
            Flags = (byte)(subscribed ? 1 : 0),
            ClientSeatHint = (byte)Math.Clamp(localSeat, 0, AdviceSyncCodec.NoSeat),
            RequestedView = (byte)MpTeamView.CurrentView,
            ClientVersionTag = 1,
        };
        try
        {
            net.SendMessage(new CustomMessageWrapper { Message = new AdviceSubscribeMessage { Wire = wire } });
            _sentView = wire.RequestedView;
            ModLog.Info($"[MpAdviceSync] Client {(subscribed ? "subscribe" : "unsubscribe")} sent (seat={localSeat}, view={MpTeamView.CurrentView}, attempt={_client.Attempts + 1}).");
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] Failed to send client subscription: {ex.Message}");
        }
    }

    /// <summary>Client: our screen is <paramref name="kind"/> (from the advisor's request).
    /// Asks the host for it when the snapshot we hold is for another screen.</summary>
    public void OnClientScreen(AdviceScreenKind kind)
    {
        if (kind == _clientScreen)
        {
            return;
        }
        _clientScreen = kind;
        if (_lastSnapshot == null || _lastSnapshot.ScreenKind != (byte)kind)
        {
            SendPull(force: false);
        }
    }

    private void SendPull(bool force)
    {
        if (Route() != MpClientRoute.HostSync)
        {
            return;
        }
        double now = Now;
        if (!force && now - _lastPullAt < AdviceSyncStateMachine.DefaultPullIntervalSeconds)
        {
            return;
        }
        _lastPullAt = now;
        INetGameService? net = RunManager.Instance?.NetService;
        if (net == null || HostModPresence.StateFor(net) != HostModState.Present)
        {
            return;
        }
        var wire = new AdvicePullRequestWire
        {
            ProtocolVersion = AdviceSyncStateMachine.ProtocolVersion,
            HostSessionId = _state.ClientSessionId,
            ScreenKind = (byte)_clientScreen,
            LocalSig = unchecked((uint)(_clientRoom?.GetHashCode() ?? 0) ^ (uint)_clientScreen),
        };
        try
        {
            net.SendMessage(new CustomMessageWrapper { Message = new AdvicePullRequestMessage { Wire = wire } });
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] Pull request failed: {ex.Message}");
        }
    }

    /// <summary>Client: drop the host advice shown (a boundary passed or the session ended).</summary>
    public void ClearRemoteAdvice()
    {
        _lastRemoteAdvice = null;
        _lastSnapshot = null;
    }

    private static bool IsFromHost(ulong senderId)
    {
        INetGameService? net = RunManager.Instance?.NetService;
        if (net?.Type != NetGameType.Client)
        {
            return false;
        }
        ulong? hostId = (net as INetClientGameService)?.NetClient?.HostNetId;
        return hostId == senderId;
    }

    internal void OnSessionStateReceived(AdviceSessionStateMessage msg, ulong senderId)
    {
        try
        {
            if (!msg.Valid || !IsFromHost(senderId) || msg.Wire.ProtocolVersion != AdviceSyncStateMachine.ProtocolVersion)
            {
                return;
            }
            if (msg.Wire.HostSessionId != 0 && !_state.AdoptClientSession(msg.Wire.HostSessionId))
            {
                return; // an answer from a retired host session
            }
            var status = (AdviceSessionStatus)msg.Wire.Status;
            if (!_wantSubscribed && status == AdviceSessionStatus.Active)
            {
                return; // we withdrew meanwhile
            }
            _client.OnSessionState(status, msg.Wire.Reason, Now);
            if (status != AdviceSessionStatus.Active)
            {
                ClearRemoteAdvice();
            }
            bool global = msg.Wire.ModelKind == 2;
            Callable.From(() =>
            {
                MpTeamView.Board.OnTick(MpTeamView.Board.Epoch, global);
                SimHud.Instance.EnsureMultiplayerHud();
                SimAdvisor.Instance.RefreshMpAdvice();
            }).CallDeferred();
            ModLog.Info($"[MpAdviceSync] Host session {msg.Wire.HostSessionId:x8}: status={status}, scope={(AdviceShareMode)msg.Wire.AllowedScope}, global={global}, reason={msg.Wire.Reason}.");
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
            AdviceSnapshotWire w = msg.Wire;
            if (!msg.Valid || !IsFromHost(senderId) || w.ProtocolVersion != AdviceSyncStateMachine.ProtocolVersion
                || !_wantSubscribed || !_state.AcceptReceivedSeq(w.HostSessionId, w.Seq))
            {
                return;
            }
            _client.OnSnapshot(Now);
            Callable.From(() => ApplySnapshotOnMainThread(w)).CallDeferred();
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] OnSnapshotReceived error: {ex.Message}");
        }
    }

    private void ApplySnapshotOnMainThread(AdviceSnapshotWire msg)
    {
        try
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null)
            {
                return;
            }
            int localSeat = ClientDecisionBuilder.ResolveLocalSeat(run);
            double now = Now;
            PartnerIntentBoard board = MpTeamView.Board;
            bool localCombat = CombatManager.Instance.IsInProgress;
            if (localCombat && !board.InCombat)
            {
                board.OnCombatStarted();
            }
            else if (!localCombat && board.InCombat)
            {
                board.OnCombatEnded();
            }
            board.OnTick(msg.BoardEpoch, msg.GlobalSupported);

            if (msg.TeamMoves.Count > 0)
            {
                var teamMoves = msg.TeamMoves.Select(tm => new TeamRankedMove(
                    tm.Seat, tm.SeatName, tm.Seat == localSeat, tm.IsAi, tm.Label,
                    AdviceSyncStateMachine.FromPermille(tm.ProbPermille))).ToList();
                board.OnTeamMoves(teamMoves, msg.BoardEpoch);
                TeamRankedMove best = teamMoves[0];
                board.OnTeamBest(new TeamBestIntent(best.SeatName, best.Label, best.Prob, msg.BoardEpoch));
            }

            string? waitingVoters = msg.VoteOpen ? WaitingVoterNames(run, msg.VotedMask) : null;
            foreach (WirePartnerEntry p in msg.Partners)
            {
                var opts = p.Options.Select(o => new IntentOption(o.Label, AdviceSyncStateMachine.FromPermille(o.ProbPermille), o.IsWait)).ToList();
                string? waitFor = p.WaitForSeat == localSeat ? L10n.T("you")
                    : string.IsNullOrEmpty(p.WaitForName) ? null : p.WaitForName;
                board.OnRemotePartnerSnapshot(
                    p.Seat,
                    p.Name,
                    (PartnerIntentStatus)p.Status,
                    (PartnerHold)p.Hold,
                    opts,
                    waitFor,
                    p.WaitForSeat == AdviceSyncCodec.NoSeat ? null : p.WaitForSeat,
                    string.IsNullOrEmpty(p.WaitForLabel) ? null : p.WaitForLabel,
                    string.IsNullOrEmpty(p.HistoryLine) ? null : p.HistoryLine,
                    waitingVoters,
                    now);
            }

            _lastSnapshot = msg;
            _lastRemoteAdvice = msg.RecipientOptions.Count > 0 ? ToSimAdvice(msg) : null;
            SimHud.Instance.EnsureMultiplayerHud();
            // Rendered through SimAdvisor -> SimMpM1Advisor (F8 / style / view / generation apply).
            SimAdvisor.Instance.RefreshMpAdvice();
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[MpAdviceSync] ApplySnapshotOnMainThread error: {ex.Message}");
        }
    }

    private static string? WaitingVoterNames(RunState run, byte votedMask)
    {
        var names = new List<string>();
        for (int s = 0; s < run.Players.Count && s < AdviceSyncCodec.MaxSeats; s++)
        {
            if ((votedMask & (1 << s)) == 0 && !SimAiPartner.IsPartner(run.Players[s].NetId)
                && !MpTeamView.Board.Seats.Any(kv => kv.Key == s))
            {
                names.Add(MpM1AdviceMapper.SeatName(run, s));
            }
        }
        return names.Count == 0 ? null : string.Join(", ", names);
    }

    private static SimAdvice ToSimAdvice(AdviceSnapshotWire msg)
    {
        var advice = new SimAdvice
        {
            Brain = "instinct",
            Note = msg.GlobalSupported ? "Host Sync (Global B2)" : "Host Sync (M1)",
        };
        foreach (WireOptionEntry o in msg.RecipientOptions)
        {
            advice.Options.Add(new SimAdviceOption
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
            });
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
        return advice;
    }

    /// <summary>
    /// Client, HostSync route: the host's advice for the screen we show, or a note
    /// saying why there is none (waiting, another screen, a screen only we can see,
    /// the host's server offline). Never returns advice for a different screen.
    /// </summary>
    public SimAdvice RemoteAdviceFor(AdviceScreenKind localKind)
    {
        OnClientScreen(localKind);
        if (_client.LastStatus == AdviceSessionStatus.ServerOffline)
        {
            return MpM1AdviceMapper.Unavailable(L10n.T("The host's AI server is offline; waiting for it to come back..."));
        }
        if (_client.IsSnapshotStale(Now))
        {
            SendPull(force: false);
            return MpM1AdviceMapper.Unavailable(L10n.T("No update from the host for a while; asking again..."));
        }
        AdviceSnapshotWire? snap = _lastSnapshot;
        if (snap == null || snap.ScreenKind != (byte)localKind || snap.InCombat != (localKind == AdviceScreenKind.Combat))
        {
            return MpM1AdviceMapper.Unavailable(L10n.T("Waiting for the host's advice for this screen..."));
        }
        if (snap.Unsupported)
        {
            return MpM1AdviceMapper.Unavailable(L10n.T("This choice is only on your screen; the host cannot compute advice for it."));
        }
        return _lastRemoteAdvice ?? MpM1AdviceMapper.Unavailable(L10n.T("Waiting for the host's advice for this screen..."));
    }

    /// <summary>Client, any non-HostSync route: the note to show (null = use local inference).</summary>
    public string? ClientNoteFor(MpClientRoute route, bool localReady) => route switch
    {
        MpClientRoute.HostWithoutMod when !localReady =>
            L10n.T("The host has not installed SpireCoop; to see advice, start the inference server on this computer."),
        MpClientRoute.HostPending when !localReady => L10n.T("Waiting for host advice sync..."),
        MpClientRoute.HostUnavailable when !localReady => L10n.T("The host is not sharing advice; to see advice, start the inference server on this computer."),
        _ => null,
    };

    // =====================================================================
    //  Wire builders (host)
    // =====================================================================

    private static List<WireTeamMoveEntry> BuildTeamMovesWire() =>
        MpTeamView.Board.TeamMoves.Select(m => new WireTeamMoveEntry
        {
            Seat = (byte)Math.Clamp(m.Seat, 0, AdviceSyncCodec.MaxSeats - 1),
            SeatName = m.SeatName,
            IsAi = m.IsAi,
            Label = m.Label,
            ProbPermille = AdviceSyncStateMachine.ToPermille(m.Prob),
        }).ToList();

    private static List<WirePartnerEntry> BuildPartnersWire(double now)
    {
        var list = new List<WirePartnerEntry>();
        foreach ((int seat, PartnerSeatIntent s) in MpTeamView.Board.Seats)
        {
            PartnerIntentStatus shown = MpTeamView.Board.ShownStatus(s, now);
            list.Add(new WirePartnerEntry
            {
                Seat = (byte)Math.Clamp(seat, 0, AdviceSyncCodec.MaxSeats - 1),
                Name = s.Name,
                Status = (byte)shown,
                Hold = (byte)s.Hold,
                WaitForName = s.WaitForName ?? "",
                WaitForSeat = s.WaitForSeat is int ws and >= 0 and < AdviceSyncCodec.MaxSeats ? (byte)ws : AdviceSyncCodec.NoSeat,
                WaitForLabel = s.WaitForMove ?? "",
                HistoryLine = PartnerIntentText.HistoryLine(s.History, PartnerIntentBoard.HistoryCap) ?? "",
                Options = s.Options.Take(AdviceSyncCodec.MaxPartnerOptions).Select((o, i) => new WireOptionEntry
                {
                    Label = o.Label,
                    ProbPermille = AdviceSyncStateMachine.ToPermille(o.Prob),
                    IsBest = i == 0,
                    IsWait = o.IsWait,
                }).ToList(),
            });
        }
        return list;
    }

    /// <summary>A seat's top rows of a reply, labelled. With <paramref name="rowSeats"/>
    /// (a global reply) only that seat's rows, renormalised to "if this seat acts".</summary>
    internal static List<WireOptionEntry> BuildSeatOptionsWire(
        RunState run,
        int targetSeat,
        Decision decision,
        int[] keptOrigIndices,
        int[]? rowSeats,
        DecisionReplyMessage reply)
    {
        var list = new List<WireOptionEntry>();
        if (targetSeat < 0 || targetSeat >= run.Players.Count)
        {
            return list;
        }
        List<IntentRow> own = PartnerIntentRanking.OwnRows(reply.Probs, keptOrigIndices.Length, rowSeats, targetSeat)
            .Where(r => !r.IsWait && r.Row >= 0 && r.Row < keptOrigIndices.Length)
            .ToList();
        double total = rowSeats != null ? own.Sum(r => r.Prob) : 1.0;
        for (int i = 0; i < own.Count && i < 6; i++)
        {
            IntentRow r = own[i];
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
                ProbPermille = AdviceSyncStateMachine.ToPermille(total > 0 ? r.Prob / total : 0),
                IsBest = i == 0,
                IsWait = false,
            });
        }
        return list;
    }

    private static int SeatOf(RunState run, ulong netId)
    {
        for (int i = 0; i < run.Players.Count; i++)
        {
            if (run.Players[i].NetId == netId)
            {
                return i;
            }
        }
        return -1;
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
}
