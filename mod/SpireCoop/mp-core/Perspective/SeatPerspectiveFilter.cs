using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using Sts2AiMp.Core.Protocol;

namespace Sts2AiMp.Core.Perspective;

/// <summary>
/// Pure, game-free seat perspective filtering and fairness enforcement:
///   1. Filters SPOB Table.ACTIONS rows down to a single seat (updating HEADER.N_ACTIONS,
///      GLOBAL.ACTING_SEAT, and the ACTIONS table directory row count + FNV-1a hash).
///   2. Filters TeammateCommEntry attachments by comm_mode and strictly strips:
///      - self-seat entries,
///      - unopened CardReward entries (card_reward_opened == false),
///      - hidden Crystal Sphere cells (hidden == true).
/// </summary>
public static class SeatPerspectiveFilter
{
    public const int SpobMagic = 0x424F5053; // "SPOB"
    public const int HeaderWords = 16;
    public const int GlobalWords = 64;
    public const int NTables = 16;
    public const int DirStride = 5;
    public const int DirOffsetWords = HeaderWords + GlobalWords; // 80
    public const int ActionsTableId = 15;
    public const int ActionsNCols = 7;

    // Header / Global / Action column indices from obs-schema-v1 (SchemaV1.cs)
    public const int HdMagic = 0;
    public const int HdFrameBytes = 7;
    public const int HdNTables = 8;
    public const int HdNActions = 12;
    public const int GlActingSeat = 5;
    public const int ActionSeatCol = 1;

    private const uint FnvOffsetBasis = 2166136261u;
    private const uint FnvPrime = 16777619u;

    public static uint Fnv1a32(ReadOnlySpan<byte> data)
    {
        uint h = FnvOffsetBasis;
        for (int i = 0; i < data.Length; i++)
        {
            h ^= data[i];
            h *= FnvPrime;
        }
        return h;
    }

    public static List<TeammateCommEntry> FilterTeammateComm(
        int actingSeat,
        bool commMode,
        IEnumerable<TeammateCommEntry>? rawEntries)
    {
        var result = new List<TeammateCommEntry>();
        if (!commMode || rawEntries == null)
        {
            return result;
        }
        foreach (TeammateCommEntry entry in rawEntries)
        {
            if (entry.Seat == actingSeat || entry.Seat < 0 || entry.Seat >= 4)
            {
                continue;
            }
            if (string.Equals(entry.Screen, "card_reward", StringComparison.Ordinal) && !entry.CardRewardOpened)
            {
                continue;
            }
            var safeOptions = new List<PrivateOptionEntry>(entry.Options.Count);
            foreach (PrivateOptionEntry opt in entry.Options)
            {
                if (opt.Hidden)
                {
                    continue;
                }
                safeOptions.Add(new PrivateOptionEntry
                {
                    Kind = opt.Kind,
                    Id = opt.Id,
                    Upgraded = opt.Upgraded,
                    Price = opt.Price,
                    OnSale = opt.OnSale,
                    Stocked = opt.Stocked,
                    Enabled = opt.Enabled,
                    Hidden = false,
                });
            }
            if (safeOptions.Count == 0 && entry.Intention == null)
            {
                continue;
            }
            result.Add(new TeammateCommEntry
            {
                Seat = entry.Seat,
                Screen = entry.Screen,
                CardRewardOpened = entry.CardRewardOpened,
                Options = safeOptions,
                Intention = entry.Intention,
            });
        }
        result.Sort((a, b) => a.Seat.CompareTo(b.Seat));
        return result;
    }

    public static byte[] FilterSpobActionsForSeat(ReadOnlySpan<byte> spob, int seat, out int[] keptOriginalIndices)
    {
        if (spob.Length < (DirOffsetWords + NTables * DirStride) * 4)
        {
            throw new ArgumentException("SPOB payload shorter than fixed prefix.", nameof(spob));
        }
        int magic = ReadI32(spob, HdMagic);
        if (magic != SpobMagic)
        {
            throw new ArgumentException($"Invalid SPOB magic 0x{magic:X8}.", nameof(spob));
        }
        int declaredBytes = ReadI32(spob, HdFrameBytes);
        if (declaredBytes != spob.Length)
        {
            throw new ArgumentException($"SPOB length mismatch: header={declaredBytes}, actual={spob.Length}.", nameof(spob));
        }

        int actDirWord = DirOffsetWords + ActionsTableId * DirStride;
        int actTableId = ReadI32(spob, actDirWord + 0);
        int actRows = ReadI32(spob, actDirWord + 1);
        int actCols = ReadI32(spob, actDirWord + 2);
        int actByteOff = ReadI32(spob, actDirWord + 3);
        if (actTableId != ActionsTableId || actCols != ActionsNCols)
        {
            throw new ArgumentException($"Unexpected ACTIONS directory entry (id={actTableId}, cols={actCols}).", nameof(spob));
        }

        int rowBytes = actCols * 4;
        int oldActBytes = actRows * rowBytes;
        int actEndOff = actByteOff + oldActBytes;
        if (actByteOff < 0 || actEndOff > spob.Length)
        {
            throw new ArgumentException("ACTIONS table byte range out of bounds.", nameof(spob));
        }

        var kept = new List<int>(actRows);
        for (int r = 0; r < actRows; r++)
        {
            int rowStart = actByteOff + r * rowBytes;
            int actionSeat = BinaryPrimitives.ReadInt32LittleEndian(spob.Slice(rowStart + ActionSeatCol * 4, 4));
            if (actionSeat == seat)
            {
                kept.Add(r);
            }
        }
        keptOriginalIndices = kept.ToArray();

        int newActBytes = kept.Count * rowBytes;
        int deltaBytes = newActBytes - oldActBytes;
        int newTotalBytes = spob.Length + deltaBytes;
        byte[] outBuf = new byte[newTotalBytes];

        spob.Slice(0, actByteOff).CopyTo(outBuf.AsSpan(0, actByteOff));

        for (int i = 0; i < kept.Count; i++)
        {
            int srcOff = actByteOff + kept[i] * rowBytes;
            int dstOff = actByteOff + i * rowBytes;
            spob.Slice(srcOff, rowBytes).CopyTo(outBuf.AsSpan(dstOff, rowBytes));
        }

        int trailerLen = spob.Length - actEndOff;
        if (trailerLen > 0)
        {
            int newTrailerStart = actByteOff + newActBytes;
            spob.Slice(actEndOff, trailerLen).CopyTo(outBuf.AsSpan(newTrailerStart, trailerLen));

            int nTablesTotal = ReadI32(spob, HdNTables);
            int nTrailers = nTablesTotal - NTables;
            int cursor = newTrailerStart;
            for (int t = 0; t < nTrailers && cursor + 20 <= newTotalBytes; t++)
            {
                int tRows = BinaryPrimitives.ReadInt32LittleEndian(outBuf.AsSpan(cursor + 4, 4));
                int tCols = BinaryPrimitives.ReadInt32LittleEndian(outBuf.AsSpan(cursor + 8, 4));
                int tOldOff = BinaryPrimitives.ReadInt32LittleEndian(outBuf.AsSpan(cursor + 12, 4));
                int tNewOff = tOldOff + deltaBytes;
                BinaryPrimitives.WriteInt32LittleEndian(outBuf.AsSpan(cursor + 12, 4), tNewOff);
                int dataBytes = Math.Max(0, tRows) * tCols * 4;
                cursor += 20 + dataBytes;
            }
        }

        WriteI32(outBuf, HdFrameBytes, newTotalBytes);
        WriteI32(outBuf, HdNActions, kept.Count);
        WriteI32(outBuf, HeaderWords + GlActingSeat, seat);
        WriteI32(outBuf, actDirWord + 1, kept.Count);
        uint actHash = Fnv1a32(outBuf.AsSpan(actByteOff, newActBytes));
        WriteI32(outBuf, actDirWord + 4, unchecked((int)actHash));

        return outBuf;
    }

    /// <summary>
    /// Global action table (team_global_b2/1): keeps EVERY seat's Table.ACTIONS rows and only
    /// sets GLOBAL.ACTING_SEAT to the requesting seat. <paramref name="rowSeats"/>[i] is the owner
    /// seat (ActionCol.SEAT) of row i, so a reply's action_index can be checked against the seat.
    /// </summary>
    public static byte[] GlobalSpobForSeat(ReadOnlySpan<byte> spob, int seat, out int[] rowSeats)
    {
        // Validates the frame and yields the identity of every row: FilterSpob keeps a row when
        // its seat matches, so read the seats directly instead.
        _ = FilterSpobActionsForSeat(spob, seat, out _);
        int actDirWord = DirOffsetWords + ActionsTableId * DirStride;
        int actRows = ReadI32(spob, actDirWord + 1);
        int actByteOff = ReadI32(spob, actDirWord + 3);
        int rowBytes = ActionsNCols * 4;
        rowSeats = new int[actRows];
        for (int r = 0; r < actRows; r++)
        {
            rowSeats[r] = BinaryPrimitives.ReadInt32LittleEndian(spob.Slice(actByteOff + r * rowBytes + ActionSeatCol * 4, 4));
        }
        byte[] outBuf = spob.ToArray();
        WriteI32(outBuf, HeaderWords + GlActingSeat, seat);
        return outBuf;
    }

    private static int ReadI32(ReadOnlySpan<byte> buf, int wordIndex) =>
        BinaryPrimitives.ReadInt32LittleEndian(buf.Slice(wordIndex * 4, 4));

    private static void WriteI32(byte[] buf, int wordIndex, int value) =>
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(wordIndex * 4, 4), value);
}
