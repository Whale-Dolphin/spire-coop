// SpireHostShims.cs -- minimal compile-time adapters bridging linked SpireHost.Obs &
// SpireHost.Driver/DrawPileKnowledgePatches files (MIT, Copyright (c) 2026 YuuLuo)
// to live STS2 client state via IObsStateProvider.
//
// Zero headless patches (no HeadlessPatches, no GodotApiStubs, no EnginePump, no RunDriver).

using System;
using System.Collections.Generic;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using Sts2AiMp.Mod.Encoding;
using Sts2AiMp.Mod.Entry;

namespace SpireHost.Boot
{
    internal static class GameAssemblies
    {
        public const string PinnedVersion = "v0.115.0";
    }
}

namespace SpireHost.Engine
{
    internal static class HostProfile
    {
        public static bool On => false;
        public static string[] EncNames = Array.Empty<string>();
        public static void EncLapStart() { }
        public static void EncLap(int section) { }
    }
}

namespace SpireHost.Patches
{
    internal enum PatchCategory
    {
        Instrumentation = 0,
        Fidelity = 1,
        Plumbing = 2,
        Behaviour = 3,
    }

    /// <summary>
    /// Minimal read-only PatchRegistry shim forwarding DrawPileKnowledgePatches's 14
    /// Instrumentation patches directly to the mod's Harmony instance.
    /// </summary>
    internal static class PatchRegistry
    {
        private static Harmony? _harmony;

        public static int InstalledCount { get; private set; }

        public static void AttachHarmony(Harmony harmony) => _harmony = harmony;

        public static MethodInfo M(Type type, string methodName) =>
            AccessTools.Method(type, methodName)
            ?? throw new MissingMethodException($"Patch handler {type.FullName}.{methodName} not found.");

        public static void Prefix(string id, MethodBase? target, MethodInfo prefix, PatchCategory category, string reason) =>
            Apply(id, target, prefix, postfix: null);

        public static void Postfix(string id, MethodBase? target, MethodInfo postfix, PatchCategory category, string reason) =>
            Apply(id, target, prefix: null, postfix);

        public static void PrefixPostfix(string id, MethodBase? target, MethodInfo prefix, MethodInfo postfix, PatchCategory category, string reason) =>
            Apply(id, target, prefix, postfix);

        private static void Apply(string id, MethodBase? target, MethodInfo? prefix, MethodInfo? postfix)
        {
            if (_harmony == null)
            {
                throw new InvalidOperationException($"PatchRegistry.AttachHarmony must be called before installing '{id}'.");
            }
            if (target == null)
            {
                ModLog.Warn($"[PatchRegistry] Target method missing for '{id}'; skipped.");
                return;
            }
            _harmony.Patch(
                target,
                prefix: prefix != null ? new HarmonyMethod(prefix) : null,
                postfix: postfix != null ? new HarmonyMethod(postfix) : null);
            InstalledCount++;
        }
    }
}

namespace SpireHost.Driver
{
    /// <summary>Matches SpireHost.Driver.CanonicalCardClasses delegate signature.</summary>
    public delegate void CanonicalCardClasses(
        RunContext ctx,
        IReadOnlyList<CardModel> cards,
        PileType pile,
        int seat,
        bool unpoweredPreviews,
        List<CardModel> classes,
        List<int> counts);

    /// <summary>
    /// Minimal HostSession adapter exposing the active client <see cref="RunContext"/> so linked
    /// <see cref="DrawPileKnowledgePatches"/> writes directly into <see cref="IObsStateProvider.DrawKnowledge"/>.
    /// </summary>
    internal sealed class HostSession
    {
        public static HostSession? Current { get; set; }
        private RunContext? _episode;

        /// <summary>
        /// Only expose the episode context to DrawPileKnowledgePatches during active multiplayer
        /// runs so solo runs experience zero DrawPileKnowledge instrumentation overhead/side effects.
        /// </summary>
        public RunContext? CurrentEpisode
        {
            get => SpireMentor.SimMp.IsMultiplayer ? _episode : null;
            set => _episode = value;
        }
    }

    /// <summary>Public combat counters surface read by ObsEncoder.cs:413.</summary>
    public sealed class EpisodeCounters
    {
        private readonly PublicRunCounters _inner;

        public EpisodeCounters(PublicRunCounters inner)
        {
            _inner = inner;
        }

        public long CombatsWon => _inner.CombatsWon;
        public int ElitesWon => _inner.ElitesWon;
        public int BossesWon => _inner.BossesWon;
        public int LastWonRoomType => _inner.LastWonRoomType;
        public int LastWonTotalFloor => _inner.LastWonTotalFloor;
    }

    /// <summary>
    /// Minimal RunContext adapter forwarding all ObsEncoder._ctx.* and DrawPileKnowledgePatches calls
    /// to IObsStateProvider.
    /// </summary>
    public sealed class RunContext
    {
        private readonly IObsStateProvider _provider;

        public RunContext(IObsStateProvider provider)
        {
            _provider = provider;
            Counters = new EpisodeCounters(provider.Counters);
        }

        public RunState Run => _provider.Run;
        public RunManager RunManager => _provider.RunManager;
        public EpisodeCounters Counters { get; }
        public DrawPileKnowledge DrawKnowledge => _provider.DrawKnowledge;
        public CanonicalCardClasses? CanonicalCardClasses { get; set; }

        public DecisionKind SeatScreen(int seat) => _provider.SeatScreen(seat);
        public int SeatStatusBits(int seat) => _provider.SeatStatusBits(seat);
        public bool IntentPerformed(Creature enemy) => _provider.IntentPerformed(enemy);
        public bool IsPotionQueued(PotionModel potion) => _provider.IsPotionQueued(potion);
    }
}
