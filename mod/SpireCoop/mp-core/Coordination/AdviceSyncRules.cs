using System;
using System.Collections.Generic;

namespace Sts2AiMp.Core.Coordination;

public enum AdviceShareMode
{
    Off = 0,
    OwnSeat = 1,
    TeamAll = 2,
}

public enum AdviceSessionStatus : byte
{
    DisabledByHost = 0,
    ServerOffline = 1,
    Active = 2,
    ProtocolMismatch = 3,
}

public readonly record struct AdviceSubscriber(ulong PeerId, int SeatIndex, byte RequestedView);

/// <summary>Reason words carried by AdviceSessionState (lower-case, stable on the wire).</summary>
public static class AdviceSyncReasons
{
    public const string ServerOffline = "server_offline";
    /// <summary>The host has no run yet; the client keeps retrying.</summary>
    public const string NotInRun = "not_in_run";
}

/// <summary>
/// Pure, game-free state machine and policy rules for 4-player Steam P2P advice sync.
/// Host side: per-peer subscriptions (kept across a RunState swap for peers still in the
/// run), a random 32-bit session id per host session, debounced publishing with a
/// trailing flush, per-peer pull rate limiting. Client side: (session id, seq) stale
/// packet rejection that survives a host-side reset.
/// </summary>
public sealed class AdviceSyncStateMachine
{
    public const byte ProtocolVersion = 1;
    public const double DefaultMinIntervalSeconds = 0.15;
    public const double DefaultPullIntervalSeconds = 0.5;
    private const int RetiredSessionsKept = 4;

    private readonly Dictionary<ulong, AdviceSubscriber> _subscribers = new();
    private readonly Dictionary<ulong, double> _lastPull = new();
    private uint _nextSeq;
    private double _lastPublishTime = -100.0;
    private ulong _lastPublishEpoch = ulong.MaxValue;
    private bool _pendingFlush;

    private uint _clientSessionId;
    private uint _lastReceivedSeq;
    private readonly List<uint> _retiredSessions = new();

    public AdviceShareMode ShareMode { get; set; } = AdviceShareMode.TeamAll;

    public int SubscriberCount => _subscribers.Count;

    public IEnumerable<AdviceSubscriber> Subscribers => _subscribers.Values;

    /// <summary>Host: this session's id (0 = no session yet).</summary>
    public uint HostSessionId { get; private set; }

    /// <summary>Host: a publish was throttled and still owes the latest state.</summary>
    public bool HasPendingFlush => _pendingFlush;

    /// <summary>Client: the host session the last accepted packet came from.</summary>
    public uint ClientSessionId => _clientSessionId;

    public static AdviceShareMode ParseShareMode(string? raw) =>
        (raw ?? "").Trim().ToLowerInvariant() switch
        {
            "off" or "none" or "disabled" => AdviceShareMode.Off,
            "own_seat" or "own" or "self" => AdviceShareMode.OwnSeat,
            _ => AdviceShareMode.TeamAll,
        };

    public static ushort ToPermille(double prob)
    {
        if (double.IsNaN(prob) || double.IsInfinity(prob) || prob <= 0.0)
        {
            return 0;
        }
        if (prob >= 1.0)
        {
            return 1000;
        }
        return (ushort)Math.Clamp((int)Math.Round(prob * 1000.0), 0, 1000);
    }

    public static double FromPermille(ushort permille) =>
        Math.Clamp(permille, (ushort)0, (ushort)1000) / 1000.0;

    /// <summary>A fresh non-zero 32-bit session id.</summary>
    public static uint NewSessionId(Random rng)
    {
        uint id;
        do
        {
            id = (uint)rng.NextInt64(1, 1L << 32);
        }
        while (id == 0);
        return id;
    }

    /// <summary>Everything, both roles (leaving the game / a run truly ended).</summary>
    public void Reset()
    {
        _subscribers.Clear();
        _lastPull.Clear();
        ResetPublishing();
        HostSessionId = 0;
        _clientSessionId = 0;
        _lastReceivedSeq = 0;
        _retiredSessions.Clear();
    }

    /// <summary>
    /// Host: a new RunState (new run, continue, reload). Starts a new session id and
    /// restarts Seq, but KEEPS each subscriber whose peer is in the new run (seat
    /// re-verified by <paramref name="seatOfPeer"/>, -1 = not in the run): a client's
    /// subscription can arrive before the host's own run-start hook runs.
    /// </summary>
    public void BeginHostSession(uint sessionId, Func<ulong, int> seatOfPeer)
    {
        HostSessionId = sessionId;
        ResetPublishing();
        _lastPull.Clear();
        foreach (AdviceSubscriber sub in new List<AdviceSubscriber>(_subscribers.Values))
        {
            int seat = seatOfPeer(sub.PeerId);
            if (seat < 0)
            {
                _subscribers.Remove(sub.PeerId);
            }
            else
            {
                _subscribers[sub.PeerId] = sub with { SeatIndex = seat };
            }
        }
    }

    private void ResetPublishing()
    {
        _nextSeq = 0;
        _lastPublishTime = -100.0;
        _lastPublishEpoch = ulong.MaxValue;
        _pendingFlush = false;
    }

    /// <summary>Handle a client's subscribe / unsubscribe request on the Host.</summary>
    public (AdviceSessionStatus Status, AdviceShareMode AllowedScope) HandleSubscribe(
        ulong peerId,
        int verifiedSeatIndex,
        byte protocolVersion,
        bool subscribed,
        byte requestedView,
        bool hostServerOnline)
    {
        if (!subscribed || verifiedSeatIndex < 0)
        {
            _subscribers.Remove(peerId);
            return (AdviceSessionStatus.DisabledByHost, AdviceShareMode.Off);
        }
        if (protocolVersion != ProtocolVersion)
        {
            _subscribers.Remove(peerId);
            return (AdviceSessionStatus.ProtocolMismatch, AdviceShareMode.Off);
        }
        if (ShareMode == AdviceShareMode.Off)
        {
            _subscribers.Remove(peerId);
            return (AdviceSessionStatus.DisabledByHost, AdviceShareMode.Off);
        }
        _subscribers[peerId] = new AdviceSubscriber(peerId, verifiedSeatIndex, requestedView);
        return (hostServerOnline ? AdviceSessionStatus.Active : AdviceSessionStatus.ServerOffline, ShareMode);
    }

    public bool TryGetSubscriber(ulong peerId, out AdviceSubscriber sub) => _subscribers.TryGetValue(peerId, out sub);

    public bool OnPeerDisconnected(ulong peerId)
    {
        _lastPull.Remove(peerId);
        return _subscribers.Remove(peerId);
    }

    /// <summary>Host: a subscribed peer may pull at most once per <paramref name="minInterval"/>.</summary>
    public bool AllowPull(ulong peerId, double nowSeconds, double minInterval = DefaultPullIntervalSeconds)
    {
        if (!_subscribers.ContainsKey(peerId))
        {
            return false;
        }
        if (_lastPull.TryGetValue(peerId, out double last) && nowSeconds - last < minInterval)
        {
            return false;
        }
        _lastPull[peerId] = nowSeconds;
        return true;
    }

    /// <summary>
    /// True when a new snapshot should be unicast now: always on an epoch change, else
    /// debounced. A throttled call leaves a pending flush so the last state still goes
    /// out (see <see cref="PollTrailingFlush"/>).
    /// </summary>
    public bool ShouldPublish(ulong epoch, double nowSeconds, double minIntervalSeconds = DefaultMinIntervalSeconds)
    {
        if (_subscribers.Count == 0 || ShareMode == AdviceShareMode.Off)
        {
            return false;
        }
        if (epoch != _lastPublishEpoch || nowSeconds - _lastPublishTime >= minIntervalSeconds)
        {
            return true;
        }
        _pendingFlush = true;
        return false;
    }

    /// <summary>Host tick: true once when a throttled publish is now due.</summary>
    public bool PollTrailingFlush(double nowSeconds, double minIntervalSeconds = DefaultMinIntervalSeconds)
    {
        if (!_pendingFlush)
        {
            return false;
        }
        if (_subscribers.Count == 0 || ShareMode == AdviceShareMode.Off)
        {
            _pendingFlush = false;
            return false;
        }
        if (nowSeconds - _lastPublishTime < minIntervalSeconds)
        {
            return false;
        }
        _pendingFlush = false;
        return true;
    }

    public uint MarkPublished(ulong epoch, double nowSeconds)
    {
        _lastPublishEpoch = epoch;
        _lastPublishTime = nowSeconds;
        _pendingFlush = false;
        _nextSeq = (_nextSeq + 1) & 0x00FFFFFFu;
        if (_nextSeq == 0)
        {
            _nextSeq = 1;
        }
        return _nextSeq;
    }

    /// <summary>
    /// Client: adopt the host's session id (from an ACK). A new id restarts the Seq
    /// guard; ids already retired are refused (a late packet from before a reset).
    /// </summary>
    public bool AdoptClientSession(uint sessionId)
    {
        if (sessionId == 0 || sessionId == _clientSessionId)
        {
            return sessionId != 0;
        }
        if (_retiredSessions.Contains(sessionId))
        {
            return false;
        }
        if (_clientSessionId != 0)
        {
            _retiredSessions.Add(_clientSessionId);
            if (_retiredSessions.Count > RetiredSessionsKept)
            {
                _retiredSessions.RemoveAt(0);
            }
        }
        _clientSessionId = sessionId;
        _lastReceivedSeq = 0;
        return true;
    }

    /// <summary>Client: drops out-of-order / duplicate snapshots and packets of a retired host session.</summary>
    public bool AcceptReceivedSeq(uint sessionId, uint seq)
    {
        if (seq == 0 || !AdoptClientSession(sessionId))
        {
            return false;
        }
        if (seq <= _lastReceivedSeq)
        {
            return false;
        }
        _lastReceivedSeq = seq;
        return true;
    }
}

public enum AdviceClientPhase
{
    /// <summary>Not subscribed (receive off, HUD off, or not a client).</summary>
    Idle,
    /// <summary>Subscribe sent, no answer yet (backoff retries).</summary>
    Pending,
    /// <summary>The host acknowledged but cannot serve yet (no run / server offline).</summary>
    Waiting,
    Active,
    /// <summary>DisabledByHost / ProtocolMismatch: no more retries this session.</summary>
    Rejected,
}

/// <summary>
/// Client-side subscription lifecycle: retries a subscribe the host never acknowledged
/// at 2 s / 4 s / 8 s (5 sends at most), re-subscribes while the host only waits, and
/// once Active treats a long silence as a lost subscription (heartbeat re-subscribe)
/// and reports a stale snapshot for the HUD.
/// </summary>
public sealed class AdviceClientSubscription
{
    public const int MaxAttempts = 5;
    public const double WaitingRetrySeconds = 8.0;
    public const double HeartbeatSeconds = 20.0;
    public const double SnapshotStaleSeconds = 30.0;

    private int _attempts;
    private double _nextSendAt;
    private double _lastHeardAt;
    private double _lastSnapshotAt = -1;

    public AdviceClientPhase Phase { get; private set; } = AdviceClientPhase.Idle;
    public AdviceSessionStatus? LastStatus { get; private set; }
    public string LastReason { get; private set; } = "";
    public int Attempts => _attempts;

    /// <summary>Backoff before send number <paramref name="attempt"/> + 1 (1-based attempts sent).</summary>
    public static double BackoffSeconds(int attempt) => attempt switch
    {
        <= 1 => 2.0,
        2 => 4.0,
        _ => 8.0,
    };

    /// <summary>Start (or restart) subscribing: the first send is due now.</summary>
    public void Start(double now)
    {
        Phase = AdviceClientPhase.Pending;
        _attempts = 0;
        _nextSendAt = now;
        _lastHeardAt = now;
        _lastSnapshotAt = -1;
        LastStatus = null;
        LastReason = "";
    }

    public void Stop()
    {
        Phase = AdviceClientPhase.Idle;
        _attempts = 0;
        _lastSnapshotAt = -1;
    }

    /// <summary>True when a subscribe should be sent now; the caller then calls <see cref="OnSent"/>.</summary>
    public bool ShouldSend(double now)
    {
        switch (Phase)
        {
            case AdviceClientPhase.Pending:
                return _attempts < MaxAttempts && now >= _nextSendAt;
            case AdviceClientPhase.Waiting:
                return now >= _nextSendAt;
            case AdviceClientPhase.Active:
                return now - _lastHeardAt >= HeartbeatSeconds && now >= _nextSendAt;
            default:
                return false;
        }
    }

    public void OnSent(double now)
    {
        _attempts++;
        _nextSendAt = Phase switch
        {
            AdviceClientPhase.Pending => now + BackoffSeconds(_attempts),
            AdviceClientPhase.Waiting => now + WaitingRetrySeconds,
            _ => now + BackoffSeconds(_attempts),
        };
    }

    /// <summary>True when the subscribe gave up: Pending with every attempt spent and the last backoff over.</summary>
    public bool GaveUp(double now) =>
        Phase == AdviceClientPhase.Pending && _attempts >= MaxAttempts && now >= _nextSendAt;

    public void OnSessionState(AdviceSessionStatus status, string reason, double now)
    {
        LastStatus = status;
        LastReason = reason ?? "";
        _lastHeardAt = now;
        switch (status)
        {
            case AdviceSessionStatus.Active:
                Phase = AdviceClientPhase.Active;
                _attempts = 0;
                _nextSendAt = now + HeartbeatSeconds;
                break;
            case AdviceSessionStatus.ServerOffline:
                // Acknowledged: the host keeps us subscribed when it has a run (it sends
                // Active once its server is back); without a run it does not, so ask again.
                Phase = AdviceClientPhase.Waiting;
                _nextSendAt = now + WaitingRetrySeconds;
                break;
            default:
                Phase = AdviceClientPhase.Rejected;
                break;
        }
    }

    public void OnSnapshot(double now)
    {
        _lastHeardAt = now;
        _lastSnapshotAt = now;
        if (Phase is AdviceClientPhase.Pending or AdviceClientPhase.Waiting)
        {
            // A snapshot is the host acting on our subscription: its ACK got lost.
            Phase = AdviceClientPhase.Active;
            LastStatus = AdviceSessionStatus.Active;
            _attempts = 0;
        }
        _nextSendAt = now + HeartbeatSeconds;
    }

    /// <summary>Active, and the last snapshot is older than <see cref="SnapshotStaleSeconds"/>.</summary>
    public bool IsSnapshotStale(double now) =>
        Phase == AdviceClientPhase.Active && _lastSnapshotAt >= 0 && now - _lastSnapshotAt > SnapshotStaleSeconds;
}
