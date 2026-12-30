using System;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Threading.Tasks;

namespace Sts2AiMp.Core.Protocol;

/// <summary>
/// Loopback-only (127.0.0.1) TCP client multiplexing all AI partner seats + local advisor
/// onto one local Python inference process.
/// </summary>
public sealed class InferenceClient : IDisposable
{
    private readonly int _port;
    private readonly SemaphoreSlim _writeLock = new(1, 1);
    private readonly ConcurrentDictionary<ulong, TaskCompletionSource<DecisionReplyMessage>> _pending = new();
    private TcpClient? _tcp;
    private NetworkStream? _stream;
    private CancellationTokenSource? _rxCts;
    private Task? _rxLoop;
    private long _nextRequestId;
    private volatile bool _connected;

    public InferenceClient(int port = 19042)
    {
        _port = port;
    }

    public Action<DecisionRequestMeta, ReadOnlyMemory<byte>>? OnFrame;
    public Action<DecisionReplyMessage>? OnReply;
    public Action<StateEventMessage>? OnEstimate;
    public int Port => _port;
    public TeamWinEstimate TeamWin { get; } = new();
    public bool IsConnected => _connected && _tcp != null && _tcp.Connected && _stream != null;
    public HelloAckMessage? LastHandshake { get; private set; }

    public async Task<HelloAckMessage> ConnectAndHandshakeAsync(HelloMessage hello, TimeSpan timeout, CancellationToken ct = default)
    {
        Disconnect();
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct);
        linked.CancelAfter(timeout);

        var tcp = new TcpClient { NoDelay = true };
        await tcp.ConnectAsync(IPAddress.Loopback, _port, linked.Token).ConfigureAwait(false);
        NetworkStream stream = tcp.GetStream();

        byte[] helloFrame = WireCodec.Encode(WireMessageType.Hello, hello);
        await WireCodec.WriteAsync(stream, helloFrame, linked.Token).ConfigureAwait(false);

        WireEnvelope? reply = await WireCodec.ReadAsync(stream, linked.Token).ConfigureAwait(false);
        if (reply == null || reply.Value.Type != WireMessageType.HelloAck)
        {
            tcp.Dispose();
            throw new WireProtocolException("Server closed connection or did not respond with HELLO_ACK.");
        }
        HelloAckMessage ack = WireCodec.DeserializeJson<HelloAckMessage>(reply.Value);
        if (!ack.Ok)
        {
            tcp.Dispose();
            throw new WireProtocolException("Inference server rejected handshake: " + (ack.Error ?? "unknown error"));
        }

        _tcp = tcp;
        _stream = stream;
        _connected = true;
        LastHandshake = ack;
        _rxCts = new CancellationTokenSource();
        _rxLoop = Task.Run(() => ReceiveLoopAsync(stream, _rxCts.Token));
        return ack;
    }

    public async Task<DecisionReplyMessage> RequestDecisionAsync(
        DecisionRequestMeta meta,
        ReadOnlyMemory<byte> spobFrame,
        TimeSpan timeout,
        CancellationToken ct = default)
    {
        meta.TeamWinTicket = meta.NSeats > 1 ? TeamWin.BeginRequest() : 0;
        NetworkStream stream = _stream ?? throw new InvalidOperationException("Not connected.");
        ulong reqId = meta.RequestId != 0 ? meta.RequestId : (ulong)Interlocked.Increment(ref _nextRequestId);
        meta.RequestId = reqId;

        var tcs = new TaskCompletionSource<DecisionReplyMessage>(TaskCreationOptions.RunContinuationsAsynchronously);
        if (!_pending.TryAdd(reqId, tcs))
        {
            throw new InvalidOperationException($"Duplicate in-flight request_id {reqId}.");
        }
        try
        {
            byte[] encoded = WireCodec.Encode(WireMessageType.DecisionRequest, meta, spobFrame.Span);
            OnFrame?.Invoke(meta, spobFrame);
            await SendBytesAsync(stream, encoded, ct).ConfigureAwait(false);

            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(timeout);
            using CancellationTokenRegistration reg = timeoutCts.Token.Register(
                () => tcs.TrySetCanceled(timeoutCts.Token));
            var reply = await tcs.Task.ConfigureAwait(false);
            OnReply?.Invoke(reply);
            return reply;
        }
        finally
        {
            _pending.TryRemove(reqId, out _);
        }
    }

    public async Task SendStateEventAsync(StateEventMessage evt, CancellationToken ct = default)
    {
        if (_stream is not { } stream)
        {
            return;
        }
        byte[] encoded = WireCodec.Encode(WireMessageType.StateEvent, evt);
        await SendBytesAsync(stream, encoded, ct).ConfigureAwait(false);
    }

    private async Task SendBytesAsync(NetworkStream stream, byte[] frame, CancellationToken ct)
    {
        await _writeLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            await WireCodec.WriteAsync(stream, frame, ct).ConfigureAwait(false);
        }
        finally
        {
            _writeLock.Release();
        }
    }

    private async Task ReceiveLoopAsync(NetworkStream stream, CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested)
            {
                WireEnvelope? env = await WireCodec.ReadAsync(stream, ct).ConfigureAwait(false);
                if (env == null)
                {
                    break;
                }
                switch (env.Value.Type)
                {
                    case WireMessageType.DecisionReply:
                    {
                        DecisionReplyMessage reply = WireCodec.DeserializeJson<DecisionReplyMessage>(env.Value);
                        if (_pending.TryRemove(reply.RequestId, out var tcs))
                        {
                            tcs.TrySetResult(reply);
                        }
                        break;
                    }
                    case WireMessageType.StateEvent:
                    {
                        var evt = WireCodec.DeserializeJson<StateEventMessage>(env.Value);
                        if (evt.Event == "team_win" && ReferenceEquals(_stream, stream))
                        {
                            OnEstimate?.Invoke(evt);
                            TeamWin.Observe(evt.TeamWinTicket, evt.TeamWinProbability, Environment.TickCount64);
                        }
                        break;
                    }
                    case WireMessageType.Error:
                    {
                        ErrorMessage err = WireCodec.DeserializeJson<ErrorMessage>(env.Value);
                        if (err.RequestId is ulong id && _pending.TryRemove(id, out var tcs))
                        {
                            tcs.TrySetException(new WireProtocolException($"Server error ({err.Code}): {err.Message}"));
                        }
                        break;
                    }
                    case WireMessageType.Ping:
                    {
                        PingPongMessage ping = WireCodec.DeserializeJson<PingPongMessage>(env.Value);
                        byte[] pong = WireCodec.Encode(WireMessageType.Pong, new PingPongMessage { TsMs = ping.TsMs });
                        await SendBytesAsync(stream, pong, ct).ConfigureAwait(false);
                        break;
                    }
                }
            }
        }
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            if (ReferenceEquals(_stream, stream))
            {
                _connected = false;
            }
            FailAllPending(ex);
            return;
        }
        if (ReferenceEquals(_stream, stream))
        {
            _connected = false;
        }
        FailAllPending(new WireProtocolException("Inference server disconnected."));
    }

    private void FailAllPending(Exception ex)
    {
        foreach (var kv in _pending)
        {
            if (_pending.TryRemove(kv.Key, out var tcs))
            {
                tcs.TrySetException(ex);
            }
        }
    }

    public void Disconnect()
    {
        _connected = false;
        TeamWin.Reset();
        try { _rxCts?.Cancel(); } catch { }
        try { _stream?.Dispose(); } catch { }
        try { _tcp?.Dispose(); } catch { }
        _rxCts?.Dispose();
        _rxCts = null;
        _stream = null;
        _tcp = null;
        FailAllPending(new OperationCanceledException("Client disconnected."));
    }

    public void Dispose()
    {
        Disconnect();
        _writeLock.Dispose();
    }
}
