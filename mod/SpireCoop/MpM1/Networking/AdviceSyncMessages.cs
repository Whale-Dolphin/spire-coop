// AdviceSyncMessages.cs -- BaseLib ICustomMessage wire types for 4-player Steam P2P
// advice synchronization (Host inference -> targeted unicast -> subscribed friends).
//
// FROZEN NAMESPACE: SpireCoop.Networking
// BaseLib hashes Type.FullName to derive wire message IDs; keep this namespace and
// class names stable across v0.1.x+ releases.
//
// HARD SAFETY RULE: ALL messages set ShouldBroadcast => false and ShouldBuffer => false
// so vanilla / BaseLib-only friends NEVER receive an unknown custom message.

using System;
using System.Collections.Generic;
using BaseLib.Abstracts;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using SpireMentor;

namespace SpireCoop.Networking;

public sealed class AdviceSubscribeMessage : ICustomMessage
{
    public byte ProtocolVersion;
    public byte Flags; // bit 0 = subscribed
    public byte ClientSeatHint;
    public byte RequestedView;
    public ushort ClientVersionTag;

    public AdviceSubscribeMessage() { }

    public bool ShouldBroadcast => false;
    public bool ShouldBuffer => false;
    public NetTransferMode Mode => NetTransferMode.Reliable;
    public LogLevel LogLevel => LogLevel.VeryDebug;

    public void Serialize(PacketWriter writer)
    {
        writer.WriteByte(ProtocolVersion, 8);
        writer.WriteByte(Flags, 8);
        writer.WriteByte(ClientSeatHint, 4);
        writer.WriteByte(RequestedView, 4);
        writer.WriteUShort(ClientVersionTag, 16);
    }

    public void Deserialize(PacketReader reader)
    {
        ProtocolVersion = reader.ReadByte(8);
        Flags = reader.ReadByte(8);
        ClientSeatHint = reader.ReadByte(4);
        RequestedView = reader.ReadByte(4);
        ClientVersionTag = reader.ReadUShort(16);
    }

    public void HandleMessage(ulong senderId) =>
        MpAdviceSyncManager.Instance.OnSubscribeReceived(this, senderId);
}

public sealed class AdviceSessionStateMessage : ICustomMessage
{
    public byte ProtocolVersion;
    public byte Status;
    public byte AllowedScope;
    public byte ModelKind; // 0=Unknown, 1=M1/M2, 2=GlobalB2
    public string Reason = "";

    public AdviceSessionStateMessage() { }

    public bool ShouldBroadcast => false;
    public bool ShouldBuffer => false;
    public NetTransferMode Mode => NetTransferMode.Reliable;
    public LogLevel LogLevel => LogLevel.VeryDebug;

    public void Serialize(PacketWriter writer)
    {
        writer.WriteByte(ProtocolVersion, 8);
        writer.WriteByte(Status, 4);
        writer.WriteByte(AllowedScope, 4);
        writer.WriteByte(ModelKind, 4);
        writer.WriteString(Trim(Reason, 64));
    }

    public void Deserialize(PacketReader reader)
    {
        ProtocolVersion = reader.ReadByte(8);
        Status = reader.ReadByte(4);
        AllowedScope = reader.ReadByte(4);
        ModelKind = reader.ReadByte(4);
        Reason = reader.ReadString() ?? "";
    }

    public void HandleMessage(ulong senderId) =>
        MpAdviceSyncManager.Instance.OnSessionStateReceived(this, senderId);

    internal static string Trim(string? s, int maxLen)
    {
        if (string.IsNullOrEmpty(s))
        {
            return "";
        }
        return s.Length <= maxLen ? s : s[..maxLen];
    }
}

public sealed class WireOptionEntry
{
    public string Label = "";
    public string Action = "";
    public sbyte CardIndex = -1;
    public sbyte TargetIndex = -1;
    public sbyte AllyIndex = -1;
    public sbyte Slot = -1;
    public sbyte Col = -1;
    public sbyte Row = -1;
    public ushort ProbPermille;
    public bool IsBest;
    public bool IsWait;
}

public sealed class WireTeamMoveEntry
{
    public byte Seat;
    public string SeatName = "";
    public bool IsAi;
    public string Label = "";
    public ushort ProbPermille;
}

public sealed class WirePartnerEntry
{
    public byte Seat;
    public string Name = "";
    public byte Status; // PartnerIntentStatus
    public string WaitForName = "";
    public List<WireOptionEntry> Options = new();
    public string HistoryLine = "";
}

public sealed class HostAdviceSnapshotMessage : ICustomMessage
{
    public byte ProtocolVersion;
    public uint Seq;
    public ulong BoardEpoch;
    public byte Flags; // bit 0 = InCombat, bit 1 = GlobalSupported, bit 2 = CommOn
    public List<WireOptionEntry> RecipientOptions = new();
    public List<WireTeamMoveEntry> TeamMoves = new();
    public List<WirePartnerEntry> Partners = new();

    public HostAdviceSnapshotMessage() { }

    public bool ShouldBroadcast => false;
    public bool ShouldBuffer => false;
    public NetTransferMode Mode => NetTransferMode.Reliable;
    public LogLevel LogLevel => LogLevel.VeryDebug;

    public bool InCombat => (Flags & 1) != 0;
    public bool GlobalSupported => (Flags & 2) != 0;
    public bool CommOn => (Flags & 4) != 0;

    public void Serialize(PacketWriter writer)
    {
        writer.WriteByte(ProtocolVersion, 8);
        writer.WriteUInt(Seq, 24);
        writer.WriteULong(BoardEpoch, 64);
        writer.WriteByte(Flags, 8);

        int nOpt = Math.Min(RecipientOptions.Count, 8);
        writer.WriteByte((byte)nOpt, 4);
        for (int i = 0; i < nOpt; i++)
        {
            WriteOption(writer, RecipientOptions[i]);
        }

        int nTeam = Math.Min(TeamMoves.Count, 8);
        writer.WriteByte((byte)nTeam, 4);
        for (int i = 0; i < nTeam; i++)
        {
            WireTeamMoveEntry tm = TeamMoves[i];
            writer.WriteByte(tm.Seat, 4);
            writer.WriteBool(tm.IsAi);
            writer.WriteUShort(tm.ProbPermille, 10);
            writer.WriteString(AdviceSessionStateMessage.Trim(tm.SeatName, 32));
            writer.WriteString(AdviceSessionStateMessage.Trim(tm.Label, 48));
        }

        int nPart = Math.Min(Partners.Count, 4);
        writer.WriteByte((byte)nPart, 4);
        for (int i = 0; i < nPart; i++)
        {
            WirePartnerEntry p = Partners[i];
            writer.WriteByte(p.Seat, 4);
            writer.WriteByte(p.Status, 4);
            writer.WriteString(AdviceSessionStateMessage.Trim(p.Name, 32));
            writer.WriteString(AdviceSessionStateMessage.Trim(p.WaitForName, 32));
            writer.WriteString(AdviceSessionStateMessage.Trim(p.HistoryLine, 128));
            int po = Math.Min(p.Options.Count, 4);
            writer.WriteByte((byte)po, 4);
            for (int j = 0; j < po; j++)
            {
                WriteOption(writer, p.Options[j]);
            }
        }
    }

    public void Deserialize(PacketReader reader)
    {
        ProtocolVersion = reader.ReadByte(8);
        Seq = reader.ReadUInt(24);
        BoardEpoch = reader.ReadULong(64);
        Flags = reader.ReadByte(8);

        RecipientOptions = new List<WireOptionEntry>();
        int nOpt = reader.ReadByte(4);
        for (int i = 0; i < nOpt; i++)
        {
            RecipientOptions.Add(ReadOption(reader));
        }

        TeamMoves = new List<WireTeamMoveEntry>();
        int nTeam = reader.ReadByte(4);
        for (int i = 0; i < nTeam; i++)
        {
            byte seat = reader.ReadByte(4);
            bool isAi = reader.ReadBool();
            ushort prob = reader.ReadUShort(10);
            string seatName = reader.ReadString() ?? "";
            string label = reader.ReadString() ?? "";
            TeamMoves.Add(new WireTeamMoveEntry
            {
                Seat = seat,
                IsAi = isAi,
                ProbPermille = prob,
                SeatName = seatName,
                Label = label,
            });
        }

        Partners = new List<WirePartnerEntry>();
        int nPart = reader.ReadByte(4);
        for (int i = 0; i < nPart; i++)
        {
            byte seat = reader.ReadByte(4);
            byte status = reader.ReadByte(4);
            string name = reader.ReadString() ?? "";
            string waitFor = reader.ReadString() ?? "";
            string history = reader.ReadString() ?? "";
            int po = reader.ReadByte(4);
            var opts = new List<WireOptionEntry>(po);
            for (int j = 0; j < po; j++)
            {
                opts.Add(ReadOption(reader));
            }
            Partners.Add(new WirePartnerEntry
            {
                Seat = seat,
                Status = status,
                Name = name,
                WaitForName = waitFor,
                HistoryLine = history,
                Options = opts,
            });
        }
    }

    public void HandleMessage(ulong senderId) =>
        MpAdviceSyncManager.Instance.OnSnapshotReceived(this, senderId);

    private static void WriteOption(PacketWriter w, WireOptionEntry o)
    {
        w.WriteString(AdviceSessionStateMessage.Trim(o.Label, 48));
        w.WriteString(AdviceSessionStateMessage.Trim(o.Action, 16));
        w.WriteByte(unchecked((byte)o.CardIndex), 8);
        w.WriteByte(unchecked((byte)o.TargetIndex), 8);
        w.WriteByte(unchecked((byte)o.AllyIndex), 8);
        w.WriteByte(unchecked((byte)o.Slot), 8);
        w.WriteByte(unchecked((byte)o.Col), 8);
        w.WriteByte(unchecked((byte)o.Row), 8);
        w.WriteUShort(o.ProbPermille, 10);
        w.WriteBool(o.IsBest);
        w.WriteBool(o.IsWait);
    }

    private static WireOptionEntry ReadOption(PacketReader r) => new()
    {
        Label = r.ReadString() ?? "",
        Action = r.ReadString() ?? "",
        CardIndex = unchecked((sbyte)r.ReadByte(8)),
        TargetIndex = unchecked((sbyte)r.ReadByte(8)),
        AllyIndex = unchecked((sbyte)r.ReadByte(8)),
        Slot = unchecked((sbyte)r.ReadByte(8)),
        Col = unchecked((sbyte)r.ReadByte(8)),
        Row = unchecked((sbyte)r.ReadByte(8)),
        ProbPermille = r.ReadUShort(10),
        IsBest = r.ReadBool(),
        IsWait = r.ReadBool(),
    };
}
