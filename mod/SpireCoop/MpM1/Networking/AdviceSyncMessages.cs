// AdviceSyncMessages.cs -- BaseLib ICustomMessage wire types for 4-player Steam P2P
// advice synchronization (Host inference -> targeted unicast -> subscribed friends).
//
// FROZEN NAMESPACE: SpireCoop.Networking
// BaseLib hashes Type.FullName to derive wire message IDs; keep this namespace and
// class names stable across v0.1.x+ releases. The bit layout lives in mp-core
// (Sts2AiMp.Core.Protocol.AdviceSyncCodec, unit-tested); these classes only adapt
// sts2's PacketWriter / PacketReader to it.
//
// HARD SAFETY RULES:
//   - ALL messages set ShouldBroadcast => false and ShouldBuffer => false.
//   - A client sends nothing unless the host's handshake listed SpireCoop
//     (HostModPresence), so a vanilla / BaseLib-only host never sees an unknown id.
//   - A message that fails validation (enum out of range) is dropped by its handler.

using BaseLib.Abstracts;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using SpireMentor;
using Sts2AiMp.Core.Protocol;

namespace SpireCoop.Networking;

internal sealed class PacketBitWriter : IAdviceBitWriter
{
    private readonly PacketWriter _w;

    public PacketBitWriter(PacketWriter w) => _w = w;

    public void WriteBits(uint value, int bits)
    {
        if (bits <= 8)
        {
            _w.WriteByte((byte)value, bits);
        }
        else if (bits <= 16)
        {
            _w.WriteUShort((ushort)value, bits);
        }
        else
        {
            _w.WriteUInt(value, bits);
        }
    }

    public void WriteULong(ulong value) => _w.WriteULong(value, 64);

    public void WriteBool(bool value) => _w.WriteBool(value);

    public void WriteString(string value) => _w.WriteString(value);
}

internal sealed class PacketBitReader : IAdviceBitReader
{
    private readonly PacketReader _r;

    public PacketBitReader(PacketReader r) => _r = r;

    public uint ReadBits(int bits) =>
        bits <= 8 ? _r.ReadByte(bits)
        : bits <= 16 ? _r.ReadUShort(bits)
        : _r.ReadUInt(bits);

    public ulong ReadULong() => _r.ReadULong(64);

    public bool ReadBool() => _r.ReadBool();

    public string? ReadString() => _r.ReadString();
}

public sealed class AdviceSubscribeMessage : ICustomMessage
{
    public AdviceSubscribeWire Wire = new();
    public bool Valid = true;

    public AdviceSubscribeMessage() { }

    public bool ShouldBroadcast => false;
    public bool ShouldBuffer => false;
    public NetTransferMode Mode => NetTransferMode.Reliable;
    public LogLevel LogLevel => LogLevel.VeryDebug;

    public void Serialize(PacketWriter writer) => AdviceSyncCodec.WriteSubscribe(new PacketBitWriter(writer), Wire);

    public void Deserialize(PacketReader reader) =>
        (Wire, Valid) = AdviceSyncCodec.ReadSubscribe(new PacketBitReader(reader));

    public void HandleMessage(ulong senderId) =>
        MpAdviceSyncManager.Instance.OnSubscribeReceived(this, senderId);
}

public sealed class AdviceSessionStateMessage : ICustomMessage
{
    public AdviceSessionStateWire Wire = new();
    public bool Valid = true;

    public AdviceSessionStateMessage() { }

    public bool ShouldBroadcast => false;
    public bool ShouldBuffer => false;
    public NetTransferMode Mode => NetTransferMode.Reliable;
    public LogLevel LogLevel => LogLevel.VeryDebug;

    public void Serialize(PacketWriter writer) => AdviceSyncCodec.WriteSessionState(new PacketBitWriter(writer), Wire);

    public void Deserialize(PacketReader reader) =>
        (Wire, Valid) = AdviceSyncCodec.ReadSessionState(new PacketBitReader(reader));

    public void HandleMessage(ulong senderId) =>
        MpAdviceSyncManager.Instance.OnSessionStateReceived(this, senderId);
}

public sealed class AdvicePullRequestMessage : ICustomMessage
{
    public AdvicePullRequestWire Wire = new();
    public bool Valid = true;

    public AdvicePullRequestMessage() { }

    public bool ShouldBroadcast => false;
    public bool ShouldBuffer => false;
    // A lost pull is harmless (the next screen change or heartbeat asks again).
    public NetTransferMode Mode => NetTransferMode.Reliable;
    public LogLevel LogLevel => LogLevel.VeryDebug;

    public void Serialize(PacketWriter writer) => AdviceSyncCodec.WritePullRequest(new PacketBitWriter(writer), Wire);

    public void Deserialize(PacketReader reader) =>
        (Wire, Valid) = AdviceSyncCodec.ReadPullRequest(new PacketBitReader(reader));

    public void HandleMessage(ulong senderId) =>
        MpAdviceSyncManager.Instance.OnPullRequestReceived(this, senderId);
}

public sealed class HostAdviceSnapshotMessage : ICustomMessage
{
    public AdviceSnapshotWire Wire = new();
    public bool Valid = true;

    public HostAdviceSnapshotMessage() { }

    public bool ShouldBroadcast => false;
    public bool ShouldBuffer => false;
    public NetTransferMode Mode => NetTransferMode.Reliable;
    public LogLevel LogLevel => LogLevel.VeryDebug;

    public void Serialize(PacketWriter writer) => AdviceSyncCodec.WriteSnapshot(new PacketBitWriter(writer), Wire);

    public void Deserialize(PacketReader reader) =>
        (Wire, Valid) = AdviceSyncCodec.ReadSnapshot(new PacketBitReader(reader));

    public void HandleMessage(ulong senderId) =>
        MpAdviceSyncManager.Instance.OnSnapshotReceived(this, senderId);
}
