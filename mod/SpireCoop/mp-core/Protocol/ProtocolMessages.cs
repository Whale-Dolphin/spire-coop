using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace Sts2AiMp.Core.Protocol;

public enum WireMessageType : byte
{
    Hello = 1,
    HelloAck = 2,
    DecisionRequest = 3,
    DecisionReply = 4,
    StateEvent = 5,
    Ping = 6,
    Pong = 7,
    Error = 8,
    Goodbye = 9,
}

public static class WireFlags
{
    public const byte None = 0;
    public const byte HasSpobBinary = 1 << 0;
}

public sealed class HelloMessage
{
    [JsonPropertyName("protocol_version")] public int ProtocolVersion { get; set; } = 1;
    [JsonPropertyName("schema_version")] public int SchemaVersion { get; set; } = 1;
    [JsonPropertyName("vocab_hash")] public int VocabHash { get; set; }
    [JsonPropertyName("catalog_hash")] public int CatalogHash { get; set; }
    [JsonPropertyName("sts2_sha256")] public string Sts2Sha256 { get; set; } = "";
    [JsonPropertyName("game_version")] public string GameVersion { get; set; } = "";
    [JsonPropertyName("reset_flags")] public int ResetFlags { get; set; }
    [JsonPropertyName("client_role")] public string ClientRole { get; set; } = "host";
    /// <summary>Capability: this client can send team-wide combat action tables (team_global_b2/1).</summary>
    [JsonPropertyName("global_actions")] public bool GlobalActions { get; set; } = true;
    /// <summary>Optional mod semantic version (e.g. "0.1.1") for compatibility diagnostics.</summary>
    [JsonPropertyName("mod_version")] public string ModVersion { get; set; } = "";
}

public sealed class HelloAckMessage
{
    [JsonPropertyName("actor_hash")] public string? ActorHash { get; set; }
    [JsonPropertyName("protocol_version")] public int ProtocolVersion { get; set; } = 1;
    [JsonPropertyName("ok")] public bool Ok { get; set; }
    [JsonPropertyName("error")] public string? Error { get; set; }
    [JsonPropertyName("model_format")] public string ModelFormat { get; set; } = "";
    [JsonPropertyName("supports_wait")] public bool SupportsWait { get; set; }
    [JsonPropertyName("supports_comm")] public bool SupportsComm { get; set; }
    [JsonPropertyName("device")] public string Device { get; set; } = "cpu";
    /// <summary>Server backend scores the whole team's actions; absent (false) on older servers.</summary>
    [JsonPropertyName("global_actions")] public bool GlobalActions { get; set; }
    /// <summary>Optional human-friendly device label (e.g. "DirectML GPU", "CUDA GPU", "CPU").</summary>
    [JsonPropertyName("device_label")] public string DeviceLabel { get; set; } = "";
    /// <summary>Optional launcher/server version for update compatibility checks.</summary>
    [JsonPropertyName("launcher_version")] public string LauncherVersion { get; set; } = "";
    /// <summary>Optional minimum mod version required by this server.</summary>
    [JsonPropertyName("min_mod_version")] public string MinModVersion { get; set; } = "";
}

public sealed class PrivateOptionEntry
{
    [JsonPropertyName("kind")] public string Kind { get; set; } = "";
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("upgraded")] public int Upgraded { get; set; }
    [JsonPropertyName("price")] public int Price { get; set; } = -1;
    [JsonPropertyName("on_sale")] public bool OnSale { get; set; }
    [JsonPropertyName("stocked")] public bool Stocked { get; set; } = true;
    [JsonPropertyName("enabled")] public bool Enabled { get; set; } = true;
    [JsonPropertyName("hidden")] public bool Hidden { get; set; }
}

public sealed class TopKAction
{
    [JsonPropertyName("is_wait")] public bool IsWait { get; set; }
    [JsonPropertyName("action_index")] public int ActionIndex { get; set; }
    [JsonPropertyName("prob")] public double Prob { get; set; }
    [JsonPropertyName("logit")] public double? Logit { get; set; }
}

public sealed class IntentionSummary
{
    [JsonPropertyName("verb")] public int Verb { get; set; }
    [JsonPropertyName("summary")] public string Summary { get; set; } = "";
    [JsonPropertyName("prob")] public double Prob { get; set; }
    [JsonPropertyName("top_k")] public List<TopKAction> TopK { get; set; } = new();
}

public sealed class TeammateCommEntry
{
    [JsonPropertyName("seat")] public int Seat { get; set; }
    [JsonPropertyName("screen")] public string Screen { get; set; } = "none";
    [JsonPropertyName("card_reward_opened")] public bool CardRewardOpened { get; set; }
    [JsonPropertyName("options")] public List<PrivateOptionEntry> Options { get; set; } = new();
    [JsonPropertyName("intention")] public IntentionSummary? Intention { get; set; }
}

public sealed class DecisionRequestMeta
{
    [JsonPropertyName("request_id")] public ulong RequestId { get; set; }
    [JsonPropertyName("seat")] public int Seat { get; set; }
    [JsonPropertyName("n_seats")] public int NSeats { get; set; }
    [JsonPropertyName("mode")] public string Mode { get; set; } = "partner";
    [JsonPropertyName("allow_wait")] public bool AllowWait { get; set; }
    [JsonPropertyName("comm_mode")] public bool CommMode { get; set; }
    [JsonPropertyName("board_epoch")] public ulong BoardEpoch { get; set; }
    [JsonPropertyName("teammate_comm")] public List<TeammateCommEntry> TeammateComm { get; set; } = new();
    [JsonPropertyName("waiting_rel_seats")] public bool[]? WaitingRelSeats { get; set; }
    [JsonPropertyName("wait_streak")] public int WaitStreak { get; set; }
    [JsonPropertyName("max_wait_streak")] public int MaxWaitStreak { get; set; } = 64;
    /// <summary>COMBAT only, when HELLO_ACK negotiated it: Table.ACTIONS holds every seat's rows.</summary>
    [JsonPropertyName("global_actions")] public bool GlobalActions { get; set; }
    /// <summary>Seats played by humans (every seat without an AI partner); null = not stated.</summary>
    [JsonPropertyName("human_seats")] public int[]? HumanSeats { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    [JsonPropertyName("team_win_ticket")] public long TeamWinTicket { get; set; }
}

public sealed class DecisionReplyMessage
{
    [JsonPropertyName("request_id")] public ulong RequestId { get; set; }
    [JsonPropertyName("seat")] public int Seat { get; set; }
    [JsonPropertyName("board_epoch")] public ulong BoardEpoch { get; set; }
    [JsonPropertyName("is_wait")] public bool IsWait { get; set; }
    [JsonPropertyName("action_index")] public int ActionIndex { get; set; }
    [JsonPropertyName("action_prob")] public double ActionProb { get; set; }
    [JsonPropertyName("wait_prob")] public double WaitProb { get; set; }
    [JsonPropertyName("probs")] public List<double> Probs { get; set; } = new();
    [JsonPropertyName("value")] public double? Value { get; set; }
    [JsonPropertyName("top_k")] public List<TopKAction> TopK { get; set; } = new();
    [JsonPropertyName("comm_used")] public bool CommUsed { get; set; }
    [JsonPropertyName("latency_ms")] public double LatencyMs { get; set; }
    /// <summary>Optional coop-assist detail (vote following / treasure collision), logged only.</summary>
    [JsonPropertyName("assist")] public System.Text.Json.JsonElement? Assist { get; set; }
    /// <summary>Optional (global mode): the AI waits for this seat's row to be played first.</summary>
    [JsonPropertyName("wait_for")] public WaitForEntry? WaitFor { get; set; }
}

public sealed class WaitForEntry
{
    [JsonPropertyName("seat")] public int Seat { get; set; } = -1;
    [JsonPropertyName("action_index")] public int ActionIndex { get; set; } = -1;
    [JsonPropertyName("is_human")] public bool IsHuman { get; set; }
}

public sealed class StateEventMessage
{
    [JsonPropertyName("critic_hash")] public string? CriticHash { get; set; }
    [JsonPropertyName("team_win_ticket")] public long TeamWinTicket { get; set; }
    [JsonPropertyName("p_win")] public double? TeamWinProbability { get; set; }
    [JsonPropertyName("event")] public string Event { get; set; } = "";
    [JsonPropertyName("seat")] public int Seat { get; set; } = -1;
    [JsonPropertyName("board_epoch")] public ulong BoardEpoch { get; set; }
    [JsonPropertyName("detail")] public string Detail { get; set; } = "";
}

public sealed class PingPongMessage
{
    [JsonPropertyName("ts_ms")] public long TsMs { get; set; }
}

public sealed class ErrorMessage
{
    [JsonPropertyName("request_id")] public ulong? RequestId { get; set; }
    [JsonPropertyName("code")] public string Code { get; set; } = "";
    [JsonPropertyName("message")] public string Message { get; set; } = "";
}

public sealed class GoodbyeMessage
{
    [JsonPropertyName("reason")] public string Reason { get; set; } = "";
}
