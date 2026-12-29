// SimAiPartnerTransport.cs -- the in-memory network between the host and its
// AI partners (docs/plans/2026-11-05-ai-coop-partners.md, phase 1).
//
// A NetHost / NetClient pair the game's own net services run on, as they run
// on ENet or Steam: no socket, no port, no firewall prompt. Every packet is
// copied into the receiver's queue and delivered on the receiver's Update(),
// never inside the sender's call, so ordering and re-entrancy are those of a
// real network (one reliable, ordered channel per direction).
//
// The manifest requires v0.114.0+. Compile against the game's four-argument
// DisconnectClient and connection interface so all transport code ships in the DLL.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Connection;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using MegaCrit.Sts2.Core.Platform;
using MegaCrit.Sts2.Core.Platform.Steam;

namespace SpireMentor;

internal readonly record struct SimLoopbackPacket(byte[] Bytes, NetTransferMode Mode, int Channel);

/// <summary>The host end. Its handler is the host's NetHostGameService.</summary>
public sealed class SimLoopbackHost : NetHost
{
    /// <summary>The host's net id in a session of its own, as the game's own
    /// fastmp host uses (the null platform names it; SimAiPartnerNames shows
    /// the player's own name instead).</summary>
    public const ulong HostId = 1uL;

    private readonly ulong _hostId;

    private readonly Dictionary<ulong, SimLoopbackClient> _clients = new();
    private readonly Queue<ulong> _connected = new();
    private readonly Queue<(ulong Peer, NetErrorInfo Info)> _disconnected = new();
    private readonly Queue<(ulong From, SimLoopbackPacket Packet)> _inbox = new();
    private bool _running;

    /// <param name="hostId">The host's net id: <see cref="HostId"/> on its
    /// own, the game's host's (a Steam id) inside a <see cref="SimMixedHost"/>.</param>
    internal SimLoopbackHost(INetHostHandler handler, ulong hostId)
        : base(handler)
    {
        _hostId = hostId;
    }

    public override IEnumerable<ulong> ConnectedPeerIds => _clients.Keys.ToList();

    public override bool IsConnected => _running;

    public override ulong NetId => _hostId;

    public bool HasPeer(ulong peer) => _clients.ContainsKey(peer);

    public void Start() => _running = true;

    public override void Update()
    {
        // Connects before packets: a client's first packet (the v0.111.0
        // handshake) needs the host to know the peer.
        while (_connected.Count > 0)
        {
            _handler.OnPeerConnected(_connected.Dequeue());
        }
        while (_inbox.Count > 0)
        {
            (ulong from, SimLoopbackPacket p) = _inbox.Dequeue();
            if (_clients.ContainsKey(from))
            {
                _handler.OnPacketReceived(from, p.Bytes, p.Mode, p.Channel);
            }
        }
        while (_disconnected.Count > 0)
        {
            (ulong peer, NetErrorInfo info) = _disconnected.Dequeue();
            _handler.OnPeerDisconnected(peer, info);
        }
    }

    public override void SetHostIsClosed(bool closed)
    {
    }

    public override void SendMessageToClient(ulong peer, byte[] data, int count, NetTransferMode transfer, int lane = 0)
    {
        if (_clients.TryGetValue(peer, out SimLoopbackClient? client))
        {
            client.Deliver(new SimLoopbackPacket(Copy(data, count), transfer, lane));
        }
    }

    public override void SendMessageToAll(byte[] data, int count, NetTransferMode transfer, int lane = 0)
    {
        foreach (SimLoopbackClient client in _clients.Values.ToList())
        {
            client.Deliver(new SimLoopbackPacket(Copy(data, count), transfer, lane));
        }
    }

    public override void DisconnectClient(ulong peer, NetError why, bool immediately = false, string? debugReason = null)
    {
        if (!_clients.Remove(peer, out SimLoopbackClient? client))
        {
            return;
        }
        client.HostDropped(ErrorInfo(why, ours: false));
        _disconnected.Enqueue((peer, ErrorInfo(why, ours: true)));
    }

    public override void StopHost(NetError why, bool immediately = false)
    {
        if (Stop(why))
        {
            _handler.OnDisconnected(ErrorInfo(why, ours: true));
        }
    }

    /// <summary>Drops every partner and stops, without telling the host's
    /// service: inside a <see cref="SimMixedHost"/> the game's own host
    /// reports the stop. False if already stopped.</summary>
    internal bool Stop(NetError why)
    {
        if (!_running)
        {
            return false;
        }
        foreach (ulong id in _clients.Keys.ToList())
        {
            DisconnectClient(id, why, immediately: false);
        }
        _running = false;
        _connected.Clear();
        _inbox.Clear();
        _disconnected.Clear();
        return true;
    }

    /// <summary>A disconnect's error; <paramref name="ours"/> = this end
    /// initiated it.</summary>
    internal static NetErrorInfo ErrorInfo(NetError error, bool ours) => new(error, ours);

    public override string? GetRawLobbyIdentifier() => null;

    internal bool Accept(SimLoopbackClient client)
    {
        if (!_running || _clients.ContainsKey(client.NetId))
        {
            return false;
        }
        _clients[client.NetId] = client;
        _connected.Enqueue(client.NetId);
        return true;
    }

    internal void FromClient(ulong from, SimLoopbackPacket packet) => _inbox.Enqueue((from, packet));

    internal void ClientLeft(ulong peerId, NetError reason)
    {
        if (_clients.Remove(peerId))
        {
            _disconnected.Enqueue((peerId, ErrorInfo(reason, ours: false)));
        }
    }

    internal static byte[] Copy(byte[] bytes, int length)
    {
        // The game's PacketWriter reuses its buffer for the next message.
        var copy = new byte[length];
        Buffer.BlockCopy(bytes, 0, copy, 0, length);
        return copy;
    }
}

/// <summary>
/// The game's own host (Steam, or ENet for fastmp) with AI partners next to
/// its human clients (plan, phase 4). The host's NetHostGameService holds
/// one NetHost; this one routes by peer id: a partner's packets to the
/// loopback, everyone else's to the game's host. Both ends already call the
/// same handler (the service), so receiving needs no routing. The platform
/// stays the game's: names and invites are Steam's as before.
/// </summary>
public sealed class SimMixedHost : NetHost
{
    private readonly NetHost _game;

    internal SimMixedHost(INetHostHandler handler, NetHost game, SimLoopbackHost partners)
        : base(handler)
    {
        _game = game;
        Partners = partners;
    }

    public SimLoopbackHost Partners { get; }

    public override IEnumerable<ulong> ConnectedPeerIds => _game.ConnectedPeerIds.Concat(Partners.ConnectedPeerIds).ToList();

    public override bool IsConnected => _game.IsConnected;

    public override ulong NetId => _game.NetId;

    public override void Update()
    {
        _game.Update();
        Partners.Update();
    }

    public override void SetHostIsClosed(bool closed) => _game.SetHostIsClosed(closed);

    public override void SendMessageToClient(ulong peer, byte[] data, int count, NetTransferMode transfer, int lane = 0)
    {
        if (Partners.HasPeer(peer))
        {
            Partners.SendMessageToClient(peer, data, count, transfer, lane);
        }
        else
        {
            _game.SendMessageToClient(peer, data, count, transfer, lane);
        }
    }

    public override void SendMessageToAll(byte[] data, int count, NetTransferMode transfer, int lane = 0)
    {
        _game.SendMessageToAll(data, count, transfer, lane);
        Partners.SendMessageToAll(data, count, transfer, lane);
    }

    public override void DisconnectClient(ulong peer, NetError why, bool immediately = false, string? debugReason = null)
    {
        if (Partners.HasPeer(peer))
        {
            Partners.DisconnectClient(peer, why, immediately, debugReason);
        }
        else
        {
            _game.DisconnectClient(peer, why, immediately, debugReason);
        }
    }

    public override void StopHost(NetError why, bool immediately = false)
    {
        Partners.Stop(why);
        // The game's host reports the stop to the service, once.
        _game.StopHost(why, immediately);
    }

    public override string? GetRawLobbyIdentifier() => _game.GetRawLobbyIdentifier();
}

/// <summary>A partner's end. Its handler is the partner's NetClientGameService.</summary>
internal sealed class SimLoopbackClient : NetClient
{
    private readonly SimLoopbackHost _host;
    private readonly ulong _seatId;
    private readonly Queue<SimLoopbackPacket> _inbox = new();
    private NetErrorInfo? _dropped;
    private bool _connected;

    public SimLoopbackClient(INetClientHandler handler, SimLoopbackHost host, ulong seatId)
        : base(handler)
    {
        _host = host;
        _seatId = seatId;
    }

    public override bool IsConnected => _connected;

    public override ulong NetId => _seatId;

    public override ulong HostNetId => _host.NetId;

    /// <summary>Joins the host; the service then runs its side of the
    /// connection (v0.111.0: the handshake) from OnConnectedToHost.</summary>
    public NetErrorInfo? Connect()
    {
        _connected = true;
        if (!_host.Accept(this))
        {
            _connected = false;
            return SimLoopbackHost.ErrorInfo(NetError.InternalError, ours: false);
        }
        _handler.OnConnectedToHost();
        return null;
    }

    public override void Update()
    {
        while (_inbox.Count > 0)
        {
            SimLoopbackPacket p = _inbox.Dequeue();
            _handler.OnPacketReceived(_host.NetId, p.Bytes, p.Mode, p.Channel);
        }
        if (_dropped is NetErrorInfo info)
        {
            _dropped = null;
            _handler.OnDisconnectedFromHost(_host.NetId, info);
        }
    }

    public override void SendMessageToHost(byte[] data, int count, NetTransferMode transfer, int lane = 0)
    {
        if (_connected)
        {
            _host.FromClient(_seatId, new SimLoopbackPacket(SimLoopbackHost.Copy(data, count), transfer, lane));
        }
    }

    public override void DisconnectFromHost(NetError why, bool immediately = false)
    {
        if (!_connected)
        {
            return;
        }
        _connected = false;
        _host.ClientLeft(_seatId, why);
        _dropped = SimLoopbackHost.ErrorInfo(why, ours: true);
    }

    public override string? GetRawLobbyIdentifier() => null;

    internal void Deliver(SimLoopbackPacket packet)
    {
        if (_connected)
        {
            _inbox.Enqueue(packet);
        }
    }

    internal void HostDropped(NetErrorInfo info)
    {
        _connected = false;
        _inbox.Clear();
        _dropped = info;
    }
}

/// <summary>Initializes the partner's in-memory transport for JoinFlow.</summary>
internal sealed class SimLoopbackConnector(SimLoopbackHost host, ulong netId) : IClientConnectionInitializer
{
    public PlatformType Platform => PlatformType.None;

    public ulong? GetHostId() => host.NetId;

    public Task<NetErrorInfo?> Connect(INetClientGameService service, CancellationToken cancellationToken)
    {
        if (cancellationToken.IsCancellationRequested)
        {
            return Task.FromCanceled<NetErrorInfo?>(cancellationToken);
        }
        var client = new SimLoopbackClient(service, host, netId);
        service.Initialize(client, Platform);
        return Task.FromResult(client.Connect());
    }

    public override string ToString() => $"SimLoopbackConnector({netId})";
}

/// <summary>Builds a host NetHostGameService on the loopback transport.</summary>
internal static class SimLoopbackHosting
{
    private static readonly FieldInfo? NetHostField =
        typeof(NetHostGameService).GetField("_netHost", BindingFlags.NonPublic | BindingFlags.Instance);

    /// <summary>v0.111.0: <c>new NetHostGameService(PeerVersionInfo
    /// .LocalDefault())</c>; v0.107.1: <c>new NetHostGameService()</c>.</summary>
    public static (NetHostGameService Service, SimLoopbackHost Host) Start()
    {
        if (NetHostField == null)
        {
            throw new MissingFieldException(nameof(NetHostGameService), "_netHost");
        }
        object? version = LocalVersionInfo();
        var service = (NetHostGameService)(version != null
            ? Activator.CreateInstance(typeof(NetHostGameService), version)!
            : Activator.CreateInstance(typeof(NetHostGameService))!);
        var host = new SimLoopbackHost(service, LocalHostId());
        NetHostField.SetValue(service, host);
        host.Start();
        return (service, host);
    }

    /// <summary>
    /// Puts AI partners next to the game's own host of a lobby the player
    /// opened (Steam, or ENet for fastmp): the service's NetHost becomes a
    /// <see cref="SimMixedHost"/> over it. Idempotent. Null when the service
    /// hosts on nothing, or on the loopback alone (a session of its own).
    /// </summary>
    public static SimLoopbackHost? AttachToGameHost(NetHostGameService service)
    {
        if (NetHostField == null)
        {
            throw new MissingFieldException(nameof(NetHostGameService), "_netHost");
        }
        switch (NetHostField.GetValue(service))
        {
            case SimMixedHost mixed:
                return mixed.Partners;
            case SimLoopbackHost:
                return null;
            case NetHost game when game.IsConnected:
                var partners = new SimLoopbackHost(service, game.NetId);
                NetHostField.SetValue(service, new SimMixedHost(service, game, partners));
                partners.Start();
                return partners;
            default:
                return null;
        }
    }

    /// <summary>
    /// The host's net id in a session of its own: the player's Steam id. The
    /// run is saved under its players' ids, and "Load" checks the save
    /// against the local Steam id (RunManager.CanonicalizeSave), so a run
    /// saved under the null platform's id 1 could never be continued (the
    /// game sets such a save aside as broken). Without Steam: 1.
    /// </summary>
    private static ulong LocalHostId()
    {
        try
        {
            if (!SteamInitializer.Initialized)
            {
                return SimLoopbackHost.HostId;
            }
            ulong steam = PlatformUtil.GetLocalPlayerId(PlatformType.Steam);
            return steam != 0 ? steam : SimLoopbackHost.HostId;
        }
        catch (Exception)
        {
            return SimLoopbackHost.HostId;
        }
    }

    /// <summary>The local PeerVersionInfo (a v0.111.0-only type), or null.</summary>
    public static object? LocalVersionInfo()
    {
        Type? versionType = typeof(NetClientGameService).Assembly.GetType(typeof(NetClientGameService).Namespace + ".PeerVersionInfo");
        return versionType?.GetMethod("LocalDefault", BindingFlags.Public | BindingFlags.Static)?.Invoke(null, null);
    }
}
