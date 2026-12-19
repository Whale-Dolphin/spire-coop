// HostModPresence.cs -- does the host of this co-op game run SpireCoop?
//
// sts2 hands a client the host's PeerVersionInfo (gameplayAffectingMods / otherMods,
// entries "<mod id>-<version>") only as an argument of
// NetClientGameService.HandshakeSucceeded(peerId, versionInfo) and does not keep it,
// so a postfix records it per client service. A client never sends a SpireCoop
// message unless the host is Present: a vanilla or BaseLib-only host would get a
// custom message id it cannot decode (BaseLib looks the id up in a dictionary).
// No recorded handshake (Unknown) is treated like Absent: fail closed.

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using Sts2AiMp.Mod.Entry;

namespace SpireMentor;

internal enum HostModState
{
    Unknown,
    Present,
    Absent,
}

internal static class HostModPresence
{
    private sealed class Box
    {
        public HostModState State;
        public string Summary = "";
    }

    private static readonly ConditionalWeakTable<object, Box> ByService = new();

    public static void Install(Harmony harmony)
    {
        try
        {
            var target = AccessTools.Method(typeof(NetClientGameService), nameof(NetClientGameService.HandshakeSucceeded),
                new[] { typeof(ulong), typeof(PeerVersionInfo) });
            if (target == null)
            {
                ModLog.Warn("[HostModPresence] NetClientGameService.HandshakeSucceeded not found; friends will never subscribe to host advice.");
                return;
            }
            harmony.Patch(target, postfix: new HarmonyMethod(typeof(HostModPresence), nameof(HandshakeSucceededPostfix)));
            ModLog.Info("[HostModPresence] Watching the host's mod list (handshake).");
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[HostModPresence] Install failed ({ex.Message}); friends will never subscribe to host advice.");
        }
    }

    private static void HandshakeSucceededPostfix(NetClientGameService __instance, PeerVersionInfo versionInfo)
    {
        try
        {
            bool present = Lists(versionInfo.otherMods, versionInfo.gameplayAffectingMods);
            Box box = ByService.GetOrCreateValue(__instance);
            box.State = present ? HostModState.Present : HostModState.Absent;
            box.Summary = $"other={Join(versionInfo.otherMods)} gameplay={Join(versionInfo.gameplayAffectingMods)}";
        }
        catch (Exception ex)
        {
            ModLog.Warn($"[HostModPresence] Could not read the host's mod list: {ex.Message}");
        }
    }

    /// <summary>What the handshake of <paramref name="net"/> said about the host.</summary>
    public static HostModState StateFor(INetGameService? net) =>
        net != null && ByService.TryGetValue(net, out Box? box) ? box.State : HostModState.Unknown;

    public static string SummaryFor(INetGameService? net) =>
        net != null && ByService.TryGetValue(net, out Box? box) ? box.Summary : "";

    /// <summary>True when either list names SpireCoop ("SpireCoop-0.1.0").</summary>
    internal static bool Lists(IEnumerable<string>? otherMods, IEnumerable<string>? gameplayMods) =>
        Contains(otherMods) || Contains(gameplayMods);

    private static bool Contains(IEnumerable<string>? mods)
    {
        if (mods == null)
        {
            return false;
        }
        foreach (string m in mods)
        {
            if (m != null && (m == MainFile.ModId || m.StartsWith(MainFile.ModId + "-", StringComparison.Ordinal)))
            {
                return true;
            }
        }
        return false;
    }

    private static string Join(List<string>? mods) => mods == null ? "-" : string.Join(",", mods);
}
