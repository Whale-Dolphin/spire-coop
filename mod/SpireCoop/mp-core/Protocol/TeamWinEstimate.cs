using System;

namespace Sts2AiMp.Core.Protocol;

/// <summary>One estimate for all local seats. Replies may arrive late or omit a throttled prediction.</summary>
public sealed class TeamWinEstimate
{
    private readonly object _gate = new();
    private long _issued, _accepted, _receivedAt;
    private double? _probability;
    private bool _enabled;
    private long _startedAt = -1;

    public bool SetEnabled(bool enabled)
    {
        lock (_gate)
        {
            if (_enabled == enabled) return false;
            _enabled = enabled;
            Reset();
            return true;
        }
    }

    public long BeginRequest()
    {
        lock (_gate)
        {
            if (!_enabled) return 0;
            if (_startedAt < 0 && _receivedAt == 0) _startedAt = Environment.TickCount64;
            return ++_issued;
        }
    }

    public void Reset()
    {
        lock (_gate)
        {
            _accepted = _issued;
            _receivedAt = 0;
            _probability = null;
            _startedAt = -1;
        }
    }

    public void Observe(long ticket, double? probability, long nowMs)
    {
        if (probability != null && probability is not (>= 0 and <= 1)) return;
        lock (_gate)
        {
            if (!_enabled || ticket <= _accepted || ticket > _issued) return;
            _accepted = ticket;
            _receivedAt = nowMs;
            _probability = probability;
            _startedAt = -1;
        }
    }

    public double? Read(long nowMs)
    {
        lock (_gate) return nowMs - _receivedAt is >= 0 and < 30000 ? _probability : null;
    }

    public bool Loading(long nowMs)
    {
        lock (_gate) return _startedAt >= 0 && nowMs - _startedAt < 10000 && _probability == null;
    }

    public bool Unavailable(long nowMs)
    {
        lock (_gate) return _probability == null && ((_startedAt >= 0 && nowMs - _startedAt >= 10000)
            || (_receivedAt > 0 && _startedAt < 0 && nowMs - _receivedAt < 30000));
    }
}
