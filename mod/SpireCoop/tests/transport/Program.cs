// Run with dotnet run --project tests/transport and STS2_GAME_DIR set.
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Connection;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using MegaCrit.Sts2.Core.Platform;
using SpireMentor;

static void Check(bool ok, string detail)
{
    if (!ok) throw new InvalidOperationException(detail);
}

var handler = new Recorder();
var game = new SimLoopbackHost(handler, 91);
var partners = new SimLoopbackHost(handler, game.NetId);
NetHost mixed = new SimMixedHost(handler, game, partners);
IClientConnectionInitializer connector = new SimLoopbackConnector(partners, 3);
Check(connector.GetHostId() == 91 && connector.Platform == PlatformType.None, "join metadata");
Check(connector.Connect(null!, new CancellationToken(true)).IsCanceled, "cancel before initialize");
var humanLog = new Recorder();
var aiLog = new Recorder();
var human = new SimLoopbackClient(humanLog, game, 2);
var ai = new SimLoopbackClient(aiLog, partners, 3);
Check(ai.Connect() != null && !ai.IsConnected, "inactive host");
game.Start();
partners.Start();
Check(human.Connect() == null && ai.Connect() == null, "join");
Check(new SimLoopbackClient(aiLog, partners, 3).Connect() != null, "duplicate seat");
Check(mixed.ConnectedPeerIds.Order().SequenceEqual(new ulong[] { 2, 3 }), "combined peers");
const NetTransferMode mode = NetTransferMode.Reliable;
byte[] buffer = [7, 8];
ai.SendMessageToHost(buffer, 1, mode, 4);
mixed.SendMessageToClient(3, buffer, 1, mode, 5);
buffer[0] = 9;
mixed.SendMessageToAll(buffer, 1, mode, 6);
Check(handler.Events.Count == 0 && aiLog.Events.SequenceEqual(["joined"]), "deferred delivery");
mixed.Update();
human.Update();
ai.Update();
Check(handler.Events.SequenceEqual(["join 2", "join 3", "3:7:4"]), "join before packets");
Check(humanLog.Events.SequenceEqual(["joined", "91:9:6"]), "human broadcast only");
Check(aiLog.Events.SequenceEqual(["joined", "91:7:5", "91:9:6"]), "partner unicast and broadcast");
mixed.DisconnectClient(3, NetError.InternalError, false, "kick AI");
mixed.Update();
ai.Update();
Check(human.IsConnected && !ai.IsConnected && aiLog.Events.Last() == "drop False"
    && handler.Events.Last() == "left 3 True", "AI disconnect routing");
Check(ai.Connect() == null, "rejoin");
mixed.DisconnectClient(2, NetError.InternalError, true, "kick human");
mixed.Update();
human.Update();
Check(!human.IsConnected && ai.IsConnected && humanLog.Events.Last() == "drop False", "human disconnect routing");
ai.DisconnectFromHost(NetError.InternalError);
mixed.Update();
ai.Update();
Check(aiLog.Events.Last() == "drop True" && handler.Events.Last() == "left 3 False", "partner left");
Check(ai.Connect() == null, "join before stop");
mixed.StopHost(NetError.InternalError);
ai.Update();
Check(!game.IsConnected && !partners.IsConnected && !ai.IsConnected
    && handler.Events.Count(e => e == "stopped") == 1, "single host shutdown");
Console.WriteLine("Transport tests passed");

sealed class Recorder : INetHostHandler, INetClientHandler
{
    public readonly List<string> Events = new();
    public void Initialize(NetClient client, PlatformType platform) { }
    public void OnConnectedToHost() => Events.Add("joined");
    public void OnPeerConnected(ulong id) => Events.Add($"join {id}");
    public void OnPeerDisconnected(ulong id, NetErrorInfo info) => Events.Add($"left {id} {info.SelfInitiated}");
    public void OnDisconnected(NetErrorInfo info) => Events.Add("stopped");
    public void OnDisconnectedFromHost(ulong id, NetErrorInfo info) => Events.Add($"drop {info.SelfInitiated}");
    public void OnPacketReceived(ulong id, byte[] bytes, NetTransferMode mode, int lane)
    {
        if (mode != NetTransferMode.Reliable) throw new InvalidOperationException("transfer mode");
        Events.Add($"{id}:{bytes.Single()}:{lane}");
    }
}
