using System;
using System.Buffers.Binary;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace Sts2AiMp.Core.Protocol;

public sealed class WireProtocolException : Exception
{
    public WireProtocolException(string message, Exception? inner = null) : base(message, inner)
    {
    }
}

public readonly record struct WireEnvelope(
    WireMessageType Type,
    byte Flags,
    byte[] JsonBytes,
    byte[] BinaryPayload)
{
    public string JsonText => Encoding.UTF8.GetString(JsonBytes);
}

/// <summary>
/// Length-prefixed binary envelope codec for Protocol v1.
/// Format: [u32 LE total_len][u8 msg_type][u8 flags][u16 reserved=0][u32 LE json_len][json_bytes][optional spob_bytes]
/// where total_len = 8 + json_len + binary_len.
/// </summary>
public static class WireCodec
{
    public const int HeaderBytes = 12;
    public const int MinTotalLen = 8;
    public const int MaxTotalLen = 8 * 1024 * 1024;
    public const int SpobMagic = 0x424F5053; // "SPOB"

    public static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = false,
        WriteIndented = false,
    };

    public static bool LooksLikeHttpPrefix(ReadOnlySpan<byte> first4)
    {
        if (first4.Length < 4)
        {
            return false;
        }
        return (first4[0] == (byte)'G' && first4[1] == (byte)'E' && first4[2] == (byte)'T' && first4[3] == (byte)' ')
            || (first4[0] == (byte)'P' && first4[1] == (byte)'O' && first4[2] == (byte)'S' && first4[3] == (byte)'T')
            || (first4[0] == (byte)'P' && first4[1] == (byte)'U' && first4[2] == (byte)'T' && first4[3] == (byte)' ')
            || (first4[0] == (byte)'H' && first4[1] == (byte)'E' && first4[2] == (byte)'A' && first4[3] == (byte)'D')
            || (first4[0] == (byte)'O' && first4[1] == (byte)'P' && first4[2] == (byte)'T' && first4[3] == (byte)'I');
    }

    public static byte[] Encode<T>(WireMessageType type, T jsonPayload, ReadOnlySpan<byte> spobPayload = default)
    {
        byte[] jsonBytes = JsonSerializer.SerializeToUtf8Bytes(jsonPayload, JsonOptions);
        return EncodeRaw(type, jsonBytes, spobPayload);
    }

    public static byte[] EncodeRaw(WireMessageType type, ReadOnlySpan<byte> jsonBytes, ReadOnlySpan<byte> binaryPayload = default)
    {
        if (type == WireMessageType.DecisionRequest)
        {
            if (binaryPayload.Length < 4 || BinaryPrimitives.ReadInt32LittleEndian(binaryPayload) != SpobMagic)
            {
                throw new WireProtocolException("DECISION_REQUEST must include a valid SPOB binary frame.");
            }
        }
        long totalLenLong = 8L + jsonBytes.Length + binaryPayload.Length;
        if (totalLenLong < MinTotalLen || totalLenLong > MaxTotalLen)
        {
            throw new WireProtocolException($"Encoded message length {totalLenLong} is out of bounds [{MinTotalLen}, {MaxTotalLen}].");
        }
        uint totalLen = (uint)totalLenLong;
        byte flags = binaryPayload.Length > 0 ? WireFlags.HasSpobBinary : WireFlags.None;

        byte[] buf = new byte[4 + totalLen];
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(0, 4), totalLen);
        buf[4] = (byte)type;
        buf[5] = flags;
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(6, 2), 0);
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(8, 4), (uint)jsonBytes.Length);
        jsonBytes.CopyTo(buf.AsSpan(HeaderBytes, jsonBytes.Length));
        if (binaryPayload.Length > 0)
        {
            binaryPayload.CopyTo(buf.AsSpan(HeaderBytes + jsonBytes.Length, binaryPayload.Length));
        }
        return buf;
    }

    public static WireEnvelope DecodeFrame(ReadOnlySpan<byte> frameBytes)
    {
        if (frameBytes.Length < HeaderBytes)
        {
            throw new WireProtocolException($"Frame too short ({frameBytes.Length} bytes).");
        }
        if (LooksLikeHttpPrefix(frameBytes.Slice(0, 4)))
        {
            throw new WireProtocolException("Rejected HTTP traffic on binary inference socket.");
        }
        uint totalLen = BinaryPrimitives.ReadUInt32LittleEndian(frameBytes.Slice(0, 4));
        if (totalLen < MinTotalLen || totalLen > MaxTotalLen)
        {
            throw new WireProtocolException($"Invalid total_len {totalLen}.");
        }
        if (frameBytes.Length != 4 + (int)totalLen)
        {
            throw new WireProtocolException($"Frame length mismatch: expected {4 + totalLen}, got {frameBytes.Length}.");
        }
        return ParseBody(frameBytes.Slice(4));
    }

    public static async Task<WireEnvelope?> ReadAsync(Stream stream, CancellationToken ct = default)
    {
        byte[] lenBuf = new byte[4];
        int got = await ReadExactOrEofAsync(stream, lenBuf, ct).ConfigureAwait(false);
        if (got == 0)
        {
            return null;
        }
        if (LooksLikeHttpPrefix(lenBuf))
        {
            throw new WireProtocolException("Rejected HTTP traffic on binary inference socket.");
        }
        uint totalLen = BinaryPrimitives.ReadUInt32LittleEndian(lenBuf);
        if (totalLen < MinTotalLen || totalLen > MaxTotalLen)
        {
            throw new WireProtocolException($"Invalid total_len {totalLen}.");
        }
        byte[] body = new byte[totalLen];
        await ReadExactAsync(stream, body, ct).ConfigureAwait(false);
        return ParseBody(body);
    }

    public static async Task WriteAsync(Stream stream, byte[] encodedFrame, CancellationToken ct = default)
    {
        await stream.WriteAsync(encodedFrame.AsMemory(), ct).ConfigureAwait(false);
        await stream.FlushAsync(ct).ConfigureAwait(false);
    }

    public static T DeserializeJson<T>(in WireEnvelope env)
    {
        T? obj = JsonSerializer.Deserialize<T>(env.JsonBytes, JsonOptions);
        if (obj == null)
        {
            throw new WireProtocolException($"Failed to deserialize {typeof(T).Name} from JSON payload.");
        }
        return obj;
    }

    private static WireEnvelope ParseBody(ReadOnlySpan<byte> body)
    {
        if (body.Length < MinTotalLen)
        {
            throw new WireProtocolException($"Body too short ({body.Length} bytes).");
        }
        byte rawType = body[0];
        if (!Enum.IsDefined(typeof(WireMessageType), rawType))
        {
            throw new WireProtocolException($"Unknown wire message type {rawType}.");
        }
        WireMessageType msgType = (WireMessageType)rawType;
        byte flags = body[1];
        ushort reserved = BinaryPrimitives.ReadUInt16LittleEndian(body.Slice(2, 2));
        if (reserved != 0)
        {
            throw new WireProtocolException($"Non-zero reserved field {reserved}.");
        }
        uint jsonLen = BinaryPrimitives.ReadUInt32LittleEndian(body.Slice(4, 4));
        int payloadAvail = body.Length - 8;
        if (jsonLen > (uint)payloadAvail)
        {
            throw new WireProtocolException($"json_len {jsonLen} exceeds available payload {payloadAvail}.");
        }
        int binLen = payloadAvail - (int)jsonLen;
        bool hasFlag = (flags & WireFlags.HasSpobBinary) != 0;
        if (hasFlag != (binLen > 0))
        {
            throw new WireProtocolException($"HAS_SPOB_BINARY flag ({hasFlag}) disagrees with binary payload length ({binLen}).");
        }
        if (msgType == WireMessageType.DecisionRequest)
        {
            if (binLen < 4 || BinaryPrimitives.ReadInt32LittleEndian(body.Slice(8 + (int)jsonLen, 4)) != SpobMagic)
            {
                throw new WireProtocolException("DECISION_REQUEST missing valid SPOB magic.");
            }
        }
        byte[] jsonBytes = body.Slice(8, (int)jsonLen).ToArray();
        byte[] binBytes = binLen > 0 ? body.Slice(8 + (int)jsonLen, binLen).ToArray() : Array.Empty<byte>();
        return new WireEnvelope(msgType, flags, jsonBytes, binBytes);
    }

    private static async Task<int> ReadExactOrEofAsync(Stream stream, byte[] dst, CancellationToken ct)
    {
        int offset = 0;
        while (offset < dst.Length)
        {
            int n = await stream.ReadAsync(dst.AsMemory(offset, dst.Length - offset), ct).ConfigureAwait(false);
            if (n == 0)
            {
                if (offset == 0)
                {
                    return 0;
                }
                throw new WireProtocolException($"Unexpected EOF after {offset} of {dst.Length} bytes.");
            }
            offset += n;
        }
        return offset;
    }

    private static async Task ReadExactAsync(Stream stream, byte[] dst, CancellationToken ct)
    {
        int offset = 0;
        while (offset < dst.Length)
        {
            int n = await stream.ReadAsync(dst.AsMemory(offset, dst.Length - offset), ct).ConfigureAwait(false);
            if (n == 0)
            {
                throw new WireProtocolException($"Unexpected EOF after {offset} of {dst.Length} bytes.");
            }
            offset += n;
        }
    }
}
