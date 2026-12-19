using System;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sts2AiMp.Core.Config;

/// <summary>
/// User-local JSON settings for the STS2 multiplayer AI mod (`Sts2AiMp.conf`).
/// Uses the `.conf` extension (not `.json`) so STS2's `ModManager.ReadModsInDirRecursive`
/// does not treat the config file as a second mod manifest.
/// Never stores or references model weights (neural inference runs in the user's separate
/// local Python `spire-coop-mod-server` process over loopback TCP).
/// </summary>
public sealed class ModSettings
{
    public const int DefaultPort = 19042;
    public const int DefaultResetFlags = 15131;

    [JsonPropertyName("server_port")]
    public int ServerPort { get; set; } = DefaultPort;

    [JsonPropertyName("vocab_dir")]
    public string VocabDir { get; set; } = "";

    [JsonPropertyName("comm_mode")]
    public bool CommMode { get; set; } = true;

    [JsonPropertyName("enable_wait")]
    public bool EnableWait { get; set; } = false;

    [JsonPropertyName("reset_flags")]
    public int ResetFlags { get; set; } = DefaultResetFlags;

    [JsonPropertyName("ai_partners_menu")]
    public bool AiPartnersMenu { get; set; } = true;

    [JsonPropertyName("partner_characters")]
    public string PartnerCharacters { get; set; } = "";

    [JsonPropertyName("frame_dump_dir")]
    public string FrameDumpDir { get; set; } = "";

    [JsonPropertyName("l3_self_check")]
    public bool L3SelfCheck { get; set; } = false;

    [JsonPropertyName("inference_timeout_ms")]
    public int InferenceTimeoutMs { get; set; } = 10000;

    /// <summary>Human-first vote hold (HumanFirstVoteGate.cs), seconds; 0 disables.</summary>
    [JsonPropertyName("human_first_wait_s")]
    public double HumanFirstWaitSeconds { get; set; } = 30;

    /// <summary>Offer WAIT in combat when HELLO_ACK negotiated global_actions (team_global_b2/1).</summary>
    [JsonPropertyName("global_wait")]
    public bool GlobalWait { get; set; } = true;

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
    };

    public static ModSettings LoadOrDefault(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                string text = File.ReadAllText(path);
                ModSettings? parsed = JsonSerializer.Deserialize<ModSettings>(text, JsonOpts);
                if (parsed != null)
                {
                    parsed.Normalize();
                    return parsed;
                }
            }
        }
        catch
        {
            // Fall back to safe defaults on malformed user JSON.
        }
        var defaults = new ModSettings();
        defaults.Normalize();
        return defaults;
    }

    public void Save(string path)
    {
        Normalize();
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }
        File.WriteAllText(path, JsonSerializer.Serialize(this, JsonOpts));
    }

    public void Normalize()
    {
        if (ServerPort <= 0 || ServerPort > 65535)
        {
            ServerPort = DefaultPort;
        }
        if (InferenceTimeoutMs < 500 || InferenceTimeoutMs > 120000)
        {
            InferenceTimeoutMs = 10000;
        }
        if (ResetFlags <= 0)
        {
            ResetFlags = DefaultResetFlags;
        }
        VocabDir ??= "";
        PartnerCharacters ??= "";
        FrameDumpDir ??= "";
    }
}
