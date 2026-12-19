// AdviceSyncWire.cs -- game-free v1 wire format of the 4-player Steam P2P advice sync.
//
// The BaseLib ICustomMessage classes (MpM1/Networking/AdviceSyncMessages.cs) only adapt
// sts2's PacketWriter / PacketReader to IAdviceBitWriter / IAdviceBitReader and call
// AdviceSyncCodec, so the exact bit layout, the caps and the read-side validation are
// unit-tested without the game (tests/mp-core-tests).
//
// v1 is FROZEN once released: BaseLib routes a message by a hash of its type's full
// name, so a peer with another layout under the same name would mis-read every field.
// A future change gets a new message class and is negotiated with ProtocolVersion.
//
// Read side never trusts the peer: every string is cut to its cap, every enum is range
// checked (an out-of-range value makes the message Invalid and the receiver drops it),
// and lists longer than their cap are read in full (to stay bit-aligned) then truncated.

using System;
using System.Collections.Generic;

namespace Sts2AiMp.Core.Protocol;

/// <summary>Bit-level writer the codec targets (sts2 PacketWriter in game, a bit buffer in tests).</summary>
public interface IAdviceBitWriter
{
    /// <summary>The low <paramref name="bits"/> (1..32) bits of <paramref name="value"/>.</summary>
    void WriteBits(uint value, int bits);
    void WriteULong(ulong value);
    void WriteBool(bool value);
    void WriteString(string value);
}

public interface IAdviceBitReader
{
    uint ReadBits(int bits);
    ulong ReadULong();
    bool ReadBool();
    string? ReadString();
}

/// <summary>Which decision a snapshot's options belong to; same numbering as
/// SpireHost.Driver.DecisionKind so the host can copy it straight from a Decision.</summary>
public enum AdviceScreenKind : byte
{
    None = 0,
    Map = 1,
    Combat = 2,
    CardSelect = 3,
    Reward = 4,
    CardReward = 5,
    Event = 6,
    Shop = 7,
    Rest = 8,
    Treasure = 9,
    Confirm = 10,
    Bundle = 11,
    Crystal = 12,
    Terminal = 13,
}

public static class AdviceScreenKinds
{
    public const AdviceScreenKind Max = AdviceScreenKind.Terminal;

    /// <summary>The client's own screen as the host names it: SimScreenAdvice's
    /// <c>advice_for</c> word, or null with a fight in progress for the combat board.</summary>
    public static AdviceScreenKind FromAdviceFor(string? adviceFor, bool inCombat) => adviceFor switch
    {
        null or "" or "combat_action" => inCombat ? AdviceScreenKind.Combat : AdviceScreenKind.None,
        "map_select" => AdviceScreenKind.Map,
        "card_select" => AdviceScreenKind.CardSelect,
        "reward_screen" => AdviceScreenKind.Reward,
        "card_reward" => AdviceScreenKind.CardReward,
        "event" => AdviceScreenKind.Event,
        "shop" => AdviceScreenKind.Shop,
        "rest_site" => AdviceScreenKind.Rest,
        "treasure" or "boss_relic" => AdviceScreenKind.Treasure,
        "card_bundle" => AdviceScreenKind.Bundle,
        "crystal_sphere" => AdviceScreenKind.Crystal,
        "game_over" or "run_complete" => AdviceScreenKind.Terminal,
        _ => AdviceScreenKind.None,
    };

    /// <summary>The host computes from shared, synchronised state only for these; a
    /// friend's private prompts (card select, card reward, bundle, crystal) live on the
    /// friend's machine, so the host answers them with Unsupported.</summary>
    public static bool HostCanCompute(AdviceScreenKind kind) => kind is AdviceScreenKind.Combat
        or AdviceScreenKind.Map or AdviceScreenKind.Event or AdviceScreenKind.Shop
        or AdviceScreenKind.Rest or AdviceScreenKind.Treasure or AdviceScreenKind.Reward;
}

public sealed class AdviceSubscribeWire
{
    public byte ProtocolVersion;
    /// <summary>bit 0 = subscribed (0 = unsubscribe).</summary>
    public byte Flags;
    public byte ClientSeatHint;
    /// <summary>MpAdviceView of the client (0 Me, 1 Ai, 2 AiAndMe, 3 All).</summary>
    public byte RequestedView;
    public ushort ClientVersionTag;

    public bool Subscribed => (Flags & 1) != 0;
}

public sealed class AdviceSessionStateWire
{
    public byte ProtocolVersion;
    public uint HostSessionId;
    public byte Status;
    public byte AllowedScope;
    /// <summary>0 = unknown, 1 = M1/M2 seat model, 2 = Global B2 team model.</summary>
    public byte ModelKind;
    public string Reason = "";
}

/// <summary>Client -> host: "my screen changed, send me the latest" (rate limited by the host).</summary>
public sealed class AdvicePullRequestWire
{
    public byte ProtocolVersion;
    public uint HostSessionId;
    public byte ScreenKind;
    public uint LocalSig;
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
    /// <summary>PartnerIntentStatus (0 Idle .. 4 Acted).</summary>
    public byte Status;
    /// <summary>PartnerHold (0 FirstPlay, 1 EndTurn, 2 HumanVotes); meaningful while Held.</summary>
    public byte Hold;
    public string WaitForName = "";
    /// <summary>The seat this AI waits on (WAIT reply's wait_for), or <see cref="AdviceSyncCodec.NoSeat"/>.</summary>
    public byte WaitForSeat = AdviceSyncCodec.NoSeat;
    /// <summary>The awaited teammate's move, e.g. "Bash -> Nibbit".</summary>
    public string WaitForLabel = "";
    public List<WireOptionEntry> Options = new();
    public string HistoryLine = "";
}

public sealed class AdviceSnapshotWire
{
    public const byte FlagInCombat = 1;
    public const byte FlagGlobalSupported = 2;
    public const byte FlagCommOn = 4;
    /// <summary>The host cannot read the recipient's current screen (a private prompt).</summary>
    public const byte FlagUnsupported = 8;
    /// <summary>A shared vote (map / event / treasure) is open; see <see cref="VotedMask"/>.</summary>
    public const byte FlagVoteOpen = 16;

    public byte ProtocolVersion;
    public uint HostSessionId;
    /// <summary>24-bit, never 0 on a published snapshot.</summary>
    public uint Seq;
    public ulong BoardEpoch;
    public byte Flags;
    public byte ScreenKind;
    /// <summary>bit i = seat i has voted in the open shared vote.</summary>
    public byte VotedMask;
    public List<WireOptionEntry> RecipientOptions = new();
    public List<WireTeamMoveEntry> TeamMoves = new();
    public List<WirePartnerEntry> Partners = new();

    public bool InCombat => (Flags & FlagInCombat) != 0;
    public bool GlobalSupported => (Flags & FlagGlobalSupported) != 0;
    public bool CommOn => (Flags & FlagCommOn) != 0;
    public bool Unsupported => (Flags & FlagUnsupported) != 0;
    public bool VoteOpen => (Flags & FlagVoteOpen) != 0;
}

/// <summary>A decoded message plus whether it passed validation.</summary>
public readonly record struct WireRead<T>(T Value, bool Valid);

public static class AdviceSyncCodec
{
    public const byte NoSeat = 15;
    public const int MaxSeats = 4;

    public const int MaxRecipientOptions = 8;
    public const int MaxTeamMoves = 8;
    public const int MaxPartners = 4;
    public const int MaxPartnerOptions = 4;

    public const int LabelCap = 48;
    public const int ActionCap = 16;
    public const int NameCap = 32;
    public const int HistoryCap = 128;
    public const int ReasonCap = 64;

    /// <summary>Highest valid values of the byte-coded enums (read-side range checks).</summary>
    public const byte MaxSessionStatus = 3;
    public const byte MaxShareScope = 2;
    public const byte MaxModelKind = 2;
    public const byte MaxPartnerStatus = 4;
    public const byte MaxPartnerHold = 2;
    public const byte MaxRequestedView = 3;

    private const int SeqBits = 24;
    private const int PermilleBits = 10;
    private const int CountBits = 4;

    public static string Cap(string? s, int maxLen)
    {
        if (string.IsNullOrEmpty(s))
        {
            return "";
        }
        return s.Length <= maxLen ? s : s[..maxLen];
    }

    // ---- subscribe ---------------------------------------------------------

    public static void WriteSubscribe(IAdviceBitWriter w, AdviceSubscribeWire m)
    {
        w.WriteBits(m.ProtocolVersion, 8);
        w.WriteBits(m.Flags, 8);
        w.WriteBits(Math.Min(m.ClientSeatHint, NoSeat), 4);
        w.WriteBits(Math.Min(m.RequestedView, (byte)15), 4);
        w.WriteBits(m.ClientVersionTag, 16);
    }

    public static WireRead<AdviceSubscribeWire> ReadSubscribe(IAdviceBitReader r)
    {
        var m = new AdviceSubscribeWire
        {
            ProtocolVersion = (byte)r.ReadBits(8),
            Flags = (byte)r.ReadBits(8),
            ClientSeatHint = (byte)r.ReadBits(4),
            RequestedView = (byte)r.ReadBits(4),
            ClientVersionTag = (ushort)r.ReadBits(16),
        };
        return new(m, m.RequestedView <= MaxRequestedView);
    }

    // ---- session state (host -> client ACK / status) -----------------------

    public static void WriteSessionState(IAdviceBitWriter w, AdviceSessionStateWire m)
    {
        w.WriteBits(m.ProtocolVersion, 8);
        w.WriteBits(m.HostSessionId, 32);
        w.WriteBits(m.Status, 4);
        w.WriteBits(m.AllowedScope, 4);
        w.WriteBits(m.ModelKind, 4);
        w.WriteString(Cap(m.Reason, ReasonCap));
    }

    public static WireRead<AdviceSessionStateWire> ReadSessionState(IAdviceBitReader r)
    {
        var m = new AdviceSessionStateWire
        {
            ProtocolVersion = (byte)r.ReadBits(8),
            HostSessionId = r.ReadBits(32),
            Status = (byte)r.ReadBits(4),
            AllowedScope = (byte)r.ReadBits(4),
            ModelKind = (byte)r.ReadBits(4),
            Reason = Cap(r.ReadString(), ReasonCap),
        };
        bool valid = m.Status <= MaxSessionStatus && m.AllowedScope <= MaxShareScope && m.ModelKind <= MaxModelKind;
        return new(m, valid);
    }

    // ---- pull request (client -> host) -------------------------------------

    public static void WritePullRequest(IAdviceBitWriter w, AdvicePullRequestWire m)
    {
        w.WriteBits(m.ProtocolVersion, 8);
        w.WriteBits(m.HostSessionId, 32);
        w.WriteBits(m.ScreenKind, 4);
        w.WriteBits(m.LocalSig, 32);
    }

    public static WireRead<AdvicePullRequestWire> ReadPullRequest(IAdviceBitReader r)
    {
        var m = new AdvicePullRequestWire
        {
            ProtocolVersion = (byte)r.ReadBits(8),
            HostSessionId = r.ReadBits(32),
            ScreenKind = (byte)r.ReadBits(4),
            LocalSig = r.ReadBits(32),
        };
        return new(m, m.ScreenKind <= (byte)AdviceScreenKinds.Max);
    }

    // ---- snapshot (host -> one subscribed client) ---------------------------

    public static void WriteSnapshot(IAdviceBitWriter w, AdviceSnapshotWire m)
    {
        w.WriteBits(m.ProtocolVersion, 8);
        w.WriteBits(m.HostSessionId, 32);
        w.WriteBits(m.Seq & 0x00FFFFFFu, SeqBits);
        w.WriteULong(m.BoardEpoch);
        w.WriteBits(m.Flags, 8);
        w.WriteBits(m.ScreenKind, 4);
        w.WriteBits(m.VotedMask, 4);

        int nOpt = Math.Min(m.RecipientOptions.Count, MaxRecipientOptions);
        w.WriteBits((uint)nOpt, CountBits);
        for (int i = 0; i < nOpt; i++)
        {
            WriteOption(w, m.RecipientOptions[i]);
        }

        int nTeam = Math.Min(m.TeamMoves.Count, MaxTeamMoves);
        w.WriteBits((uint)nTeam, CountBits);
        for (int i = 0; i < nTeam; i++)
        {
            WireTeamMoveEntry tm = m.TeamMoves[i];
            w.WriteBits(Math.Min(tm.Seat, NoSeat), 4);
            w.WriteBool(tm.IsAi);
            w.WriteBits(Math.Min(tm.ProbPermille, (ushort)1000), PermilleBits);
            w.WriteString(Cap(tm.SeatName, NameCap));
            w.WriteString(Cap(tm.Label, LabelCap));
        }

        int nPart = Math.Min(m.Partners.Count, MaxPartners);
        w.WriteBits((uint)nPart, CountBits);
        for (int i = 0; i < nPart; i++)
        {
            WirePartnerEntry p = m.Partners[i];
            w.WriteBits(Math.Min(p.Seat, NoSeat), 4);
            w.WriteBits(p.Status, 4);
            w.WriteBits(p.Hold, 2);
            w.WriteBits(Math.Min(p.WaitForSeat, NoSeat), 4);
            w.WriteString(Cap(p.Name, NameCap));
            w.WriteString(Cap(p.WaitForName, NameCap));
            w.WriteString(Cap(p.WaitForLabel, LabelCap));
            w.WriteString(Cap(p.HistoryLine, HistoryCap));
            int po = Math.Min(p.Options.Count, MaxPartnerOptions);
            w.WriteBits((uint)po, CountBits);
            for (int j = 0; j < po; j++)
            {
                WriteOption(w, p.Options[j]);
            }
        }
    }

    public static WireRead<AdviceSnapshotWire> ReadSnapshot(IAdviceBitReader r)
    {
        bool valid = true;
        var m = new AdviceSnapshotWire
        {
            ProtocolVersion = (byte)r.ReadBits(8),
            HostSessionId = r.ReadBits(32),
            Seq = r.ReadBits(SeqBits),
            BoardEpoch = r.ReadULong(),
            Flags = (byte)r.ReadBits(8),
            ScreenKind = (byte)r.ReadBits(4),
            VotedMask = (byte)r.ReadBits(4),
        };
        valid &= m.ScreenKind <= (byte)AdviceScreenKinds.Max;

        int nOpt = (int)r.ReadBits(CountBits);
        for (int i = 0; i < nOpt; i++)
        {
            WireOptionEntry o = ReadOption(r, ref valid);
            if (i < MaxRecipientOptions)
            {
                m.RecipientOptions.Add(o);
            }
        }

        int nTeam = (int)r.ReadBits(CountBits);
        for (int i = 0; i < nTeam; i++)
        {
            var tm = new WireTeamMoveEntry
            {
                Seat = (byte)r.ReadBits(4),
                IsAi = r.ReadBool(),
                ProbPermille = (ushort)r.ReadBits(PermilleBits),
                SeatName = Cap(r.ReadString(), NameCap),
                Label = Cap(r.ReadString(), LabelCap),
            };
            valid &= tm.Seat < MaxSeats && tm.ProbPermille <= 1000;
            if (i < MaxTeamMoves)
            {
                m.TeamMoves.Add(tm);
            }
        }

        int nPart = (int)r.ReadBits(CountBits);
        for (int i = 0; i < nPart; i++)
        {
            var p = new WirePartnerEntry
            {
                Seat = (byte)r.ReadBits(4),
                Status = (byte)r.ReadBits(4),
                Hold = (byte)r.ReadBits(2),
                WaitForSeat = (byte)r.ReadBits(4),
                Name = Cap(r.ReadString(), NameCap),
                WaitForName = Cap(r.ReadString(), NameCap),
                WaitForLabel = Cap(r.ReadString(), LabelCap),
                HistoryLine = Cap(r.ReadString(), HistoryCap),
            };
            valid &= p.Seat < MaxSeats && p.Status <= MaxPartnerStatus && p.Hold <= MaxPartnerHold
                     && (p.WaitForSeat < MaxSeats || p.WaitForSeat == NoSeat);
            int po = (int)r.ReadBits(CountBits);
            for (int j = 0; j < po; j++)
            {
                WireOptionEntry o = ReadOption(r, ref valid);
                if (j < MaxPartnerOptions)
                {
                    p.Options.Add(o);
                }
            }
            if (i < MaxPartners)
            {
                m.Partners.Add(p);
            }
        }
        return new(m, valid);
    }

    private static void WriteOption(IAdviceBitWriter w, WireOptionEntry o)
    {
        w.WriteString(Cap(o.Label, LabelCap));
        w.WriteString(Cap(o.Action, ActionCap));
        w.WriteBits(unchecked((byte)o.CardIndex), 8);
        w.WriteBits(unchecked((byte)o.TargetIndex), 8);
        w.WriteBits(unchecked((byte)o.AllyIndex), 8);
        w.WriteBits(unchecked((byte)o.Slot), 8);
        w.WriteBits(unchecked((byte)o.Col), 8);
        w.WriteBits(unchecked((byte)o.Row), 8);
        w.WriteBits(Math.Min(o.ProbPermille, (ushort)1000), PermilleBits);
        w.WriteBool(o.IsBest);
        w.WriteBool(o.IsWait);
    }

    private static WireOptionEntry ReadOption(IAdviceBitReader r, ref bool valid)
    {
        var o = new WireOptionEntry
        {
            Label = Cap(r.ReadString(), LabelCap),
            Action = Cap(r.ReadString(), ActionCap),
            CardIndex = unchecked((sbyte)(byte)r.ReadBits(8)),
            TargetIndex = unchecked((sbyte)(byte)r.ReadBits(8)),
            AllyIndex = unchecked((sbyte)(byte)r.ReadBits(8)),
            Slot = unchecked((sbyte)(byte)r.ReadBits(8)),
            Col = unchecked((sbyte)(byte)r.ReadBits(8)),
            Row = unchecked((sbyte)(byte)r.ReadBits(8)),
            ProbPermille = (ushort)r.ReadBits(PermilleBits),
            IsBest = r.ReadBool(),
            IsWait = r.ReadBool(),
        };
        valid &= o.ProbPermille <= 1000;
        return o;
    }
}
