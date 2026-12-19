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

/// <summary>
/// Pure, game-free state machine and policy rules for 4-player Steam P2P advice sync.
/// Enforces: protocol version match, host privacy mode clamping, per-peer unicast tracking,
/// monotonic sequence-number stale-packet rejection, and disconnect cleanup.
/// </summary>
public sealed class AdviceSyncStateMachine
{
    public const byte ProtocolVersion = 1;
    public const double DefaultMinIntervalSeconds = 0.15;

    private readonly Dictionary<ulong, AdviceSubscriber> _subscribers = new();
    private uint _nextSeq;
    private uint _lastReceivedSeq;
    private double _lastPublishTime = -100.0;
    private ulong _lastPublishEpoch = ulong.MaxValue;

    public AdviceShareMode ShareMode { get; set; } = AdviceShareMode.TeamAll;

    public int SubscriberCount => _subscribers.Count;

    public IEnumerable<AdviceSubscriber> Subscribers => _subscribers.Values;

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

    public void Reset()
    {
        _subscribers.Clear();
        _nextSeq = 0;
        _lastReceivedSeq = 0;
        _lastPublishTime = -100.0;
        _lastPublishEpoch = ulong.MaxValue;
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

    public bool OnPeerDisconnected(ulong peerId) => _subscribers.Remove(peerId);

    /// <summary>True when a new snapshot should be unicast (always on epoch change, else debounced).</summary>
    public bool ShouldPublish(ulong epoch, double nowSeconds, double minIntervalSeconds = DefaultMinIntervalSeconds)
    {
        if (_subscribers.Count == 0 || ShareMode == AdviceShareMode.Off)
        {
            return false;
        }
        if (epoch != _lastPublishEpoch)
        {
            return true;
        }
        return nowSeconds - _lastPublishTime >= minIntervalSeconds;
    }

    public uint MarkPublished(ulong epoch, double nowSeconds)
    {
        _lastPublishEpoch = epoch;
        _lastPublishTime = nowSeconds;
        _nextSeq = (_nextSeq + 1) & 0x00FFFFFFu;
        if (_nextSeq == 0)
        {
            _nextSeq = 1;
        }
        return _nextSeq;
    }

    /// <summary>Client-side monotonic sequence guard: drops out-of-order / duplicate snapshots.</summary>
    public bool AcceptReceivedSeq(uint seq)
    {
        if (seq == 0 || seq <= _lastReceivedSeq)
        {
            return false;
        }
        _lastReceivedSeq = seq;
        return true;
    }
}
