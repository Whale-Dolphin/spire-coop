// CardSelectPromptCapture.cs -- read-only Harmony capture of all 15 CardSelectCmd.From*
// overloads, CardSelectCmd.FromChooseABundleScreen, CardRewardAlternative.Generate, and
// CrystalSphereMinigame.PlayMinigame, plus SpireHost-parity candidate rebuilding,
// canonical card-class merging, selection rules, and PlayerChoiceResult wire encoding.
//
// Design and contracts follow SpireHost (MIT License, Copyright (c) 2026 YuuLuo):
//   - SpireHost.Driver.Combat/SelectionCapture.cs
//   - SpireHost.Driver.Combat/RemoteSelection.cs
//   - SpireHost.Driver.Combat/CardSelection.cs (SelectionRules & CanonicalCandidates)
//   - SpireHost.Driver.Events/EventPatches.cs (Bundle & Crystal remote capture)
//   - SpireHost.Driver.Rooms/RoomsPatches.cs (CardRewardAlternative.Generate capture)
//
// Zero GodotSharp dependency: directly callable from headless offline parity tests.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Combat;

namespace Sts2AiMp.Mod.Patches;

/// <summary>
/// Prompt metadata captured read-only from any of the 15 CardSelectCmd.From* overloads.
/// Mirrors SpireHost.Driver.Combat.SelectionPrompt.
/// </summary>
public sealed class CapturedCardSelectPrompt
{
    public long Serial;
    public CardSelectEntry Entry;
    public CardSelectEntry InnerEntry;
    public CardSelectKind Kind;
    public Player Player = null!;
    public bool HasPrefs;
    public CardSelectorPrefs Prefs;
    public bool CanSkip;
    public CardPile? Pile;
    public PileType? PileType;
    public AbstractModel? SourceModel;
    public PlayerChoiceContext? ChoiceContext;
    public ChoiceContextKind ContextKind;
    public IReadOnlyList<CardModel>? GivenCards;
    public List<CardCreationResult>? GivenResults;
    public bool HasFilter;
    public Func<CardModel, bool>? Filter;
    public Func<CardModel, int>? SortingOrder;
    public EnchantmentModel? Enchantment;
    public int EnchantmentAmount;
    public Func<CardModel, CardTransformation>? CardToTransformation;
    public int ExpectMin;
    public int ExpectMax;
    public Task? Task;
    public bool Asked;

    internal CardSelectEntry AwaitingInner;
    internal CardSelectEntry AwaitingInner2;

    public override string ToString() =>
        $"#{Serial} {Entry}/{Kind} player {Player?.NetId} min {ExpectMin} max {ExpectMax}";
}

public sealed class CapturedBundlePrompt
{
    public Player Player = null!;
    public IReadOnlyList<IReadOnlyList<CardModel>> Bundles = null!;
    public bool CanSkip;
    public uint ChoiceId;
}

internal sealed class CardSelectCaptureScope
{
    public CapturedCardSelectPrompt Prompt = null!;
    public CapturedCardSelectPrompt? Previous;
    public bool Created;
}

/// <summary>
/// Effective completion rules of a CardSelectCmd prompt (mirrors SpireHost SelectionRules).
/// </summary>
public struct CardSelectRules
{
    public int EffMin;
    public int EffMax;
    public bool NeedConfirm;
    public bool Cancelable;
    public bool ZeroAllowed;
    public int ContextMin;
    public int ContextMax;
    public bool OnlyCancel;
    public bool SoftlockAvoided;

    public static bool IsDeckKind(CardSelectKind kind) =>
        kind == CardSelectKind.DeckUpgrade
        || kind == CardSelectKind.DeckTransform
        || kind == CardSelectKind.DeckEnchant
        || kind == CardSelectKind.DeckRemoval
        || kind == CardSelectKind.DeckGeneric;

    public static CardSelectRules Compute(CapturedCardSelectPrompt p, int n)
    {
        bool manual;
        int lo;
        int hi;
        int prefMin = p.HasPrefs ? Math.Max(0, p.Prefs.MinSelect) : 0;
        int prefMax = p.HasPrefs ? p.Prefs.MaxSelect : 0;

        switch (p.Kind)
        {
            case CardSelectKind.ChooseACard:
                lo = 1;
                hi = 1;
                manual = false;
                break;
            case CardSelectKind.HandUpgrade:
                lo = 1;
                hi = 1;
                manual = false;
                break;
            case CardSelectKind.CombatPile:
                lo = Math.Min(prefMin, n);
                hi = Math.Min(prefMax, n);
                manual = p.Prefs.RequireManualConfirmation;
                break;
            case CardSelectKind.DeckUpgrade:
                lo = prefMax;
                hi = prefMax;
                manual = p.Prefs.RequireManualConfirmation;
                break;
            case CardSelectKind.DeckEnchant:
            case CardSelectKind.DeckTransform:
            case CardSelectKind.DeckRemoval:
            case CardSelectKind.DeckGeneric:
                lo = prefMin;
                hi = prefMin != prefMax ? Math.Min(prefMax, n) : prefMax;
                if (p.Kind == CardSelectKind.DeckEnchant && lo < 1)
                {
                    lo = 1;
                }
                manual = p.Prefs.RequireManualConfirmation;
                break;
            default:
                lo = prefMin;
                hi = Math.Min(prefMax, n);
                manual = p.HasPrefs && p.Prefs.RequireManualConfirmation;
                break;
        }

        CardSelectRules r = default;
        r.Cancelable = p.HasPrefs && p.Prefs.Cancelable && IsDeckKind(p.Kind);
        bool completable = lo <= hi && hi <= n;
        if (!completable)
        {
            if (r.Cancelable)
            {
                r.OnlyCancel = true;
                lo = 1;
                hi = 0;
            }
            else
            {
                r.SoftlockAvoided = true;
                hi = Math.Min(Math.Max(prefMax, 1), n);
                lo = hi;
            }
        }
        r.EffMin = lo;
        r.EffMax = hi;
        bool fixedCount = p.Kind == CardSelectKind.ChooseACard || p.Kind == CardSelectKind.HandUpgrade;
        r.NeedConfirm = !fixedCount && (manual || lo != hi);
        r.ZeroAllowed = (lo == 0 || (p.Kind == CardSelectKind.ChooseACard && p.CanSkip)) && !r.Cancelable;
        r.ContextMin = Math.Max(0, Math.Min(lo, hi));
        r.ContextMax = Math.Max(0, hi);
        if (p.Kind == CardSelectKind.ChooseACard && p.CanSkip)
        {
            r.ContextMin = 0;
        }
        return r;
    }
}

/// <summary>
/// Rebuilds raw candidates, merges identical pile cards into canonical classes, and encodes
/// picked cards to PlayerChoiceResult (mirrors SpireHost RemoteCandidates + CanonicalCandidates).
/// </summary>
public static class RemoteCardCandidateBuilder
{
    private sealed class Group
    {
        public string Key = "";
        public readonly List<CardModel> Members = new(2);
    }

    public static bool MergesCandidates(CardSelectKind kind) => kind switch
    {
        CardSelectKind.CombatPile
            or CardSelectKind.DeckUpgrade
            or CardSelectKind.DeckTransform
            or CardSelectKind.DeckEnchant
            or CardSelectKind.DeckRemoval
            or CardSelectKind.DeckGeneric => true,
        _ => false,
    };

    public static List<CardModel>? Rebuild(CapturedCardSelectPrompt p)
    {
        Player player = p.Player;
        switch (p.InnerEntry)
        {
            case CardSelectEntry.ChooseACardScreen:
                return p.GivenCards == null ? null : new List<CardModel>(p.GivenCards);
            case CardSelectEntry.SimpleGridForRewards:
                return p.GivenResults == null ? null : p.GivenResults.Select(c => c.Card).ToList();
            case CardSelectEntry.SimpleGrid:
                return p.GivenCards == null ? null : p.GivenCards.ToList();
            case CardSelectEntry.CombatPileFiltered:
            {
                CardPile? pile = p.Pile;
                if (pile == null)
                {
                    return null;
                }
                Func<CardModel, bool>? filter = p.Filter;
                IEnumerable<CardModel> enumerable = filter == null ? pile.Cards : pile.Cards.Where(filter).ToList();
                if (pile.Type == PileType.Draw)
                {
                    enumerable = from x in enumerable
                                 orderby x.Rarity, x
                                 select x;
                }
                return enumerable.ToList();
            }
            case CardSelectEntry.DeckForUpgrade:
                return PileType.Deck.GetPile(player).Cards.Where(c => c.IsUpgradable).ToList();
            case CardSelectEntry.DeckForTransformation:
                return PileType.Deck.GetPile(player).Cards.Where(c => c.Type != CardType.Quest && c.IsTransformable).ToList();
            case CardSelectEntry.DeckForEnchantmentCards:
            {
                IReadOnlyList<CardModel>? cards = p.GivenCards;
                if (cards == null)
                {
                    return null;
                }
                var list = new List<CardModel>();
                if (cards.Count > 0)
                {
                    Player owner = cards[0].Owner;
                    Dictionary<CardModel, int> indexMap = PileType.Deck.GetPile(owner).Cards
                        .Select((card, index) => new { card, index })
                        .ToDictionary(x => x.card, x => x.index);
                    list = cards.OrderBy(c => indexMap[c]).ToList();
                }
                return list;
            }
            case CardSelectEntry.DeckGeneric:
            {
                List<CardModel> source = PileType.Deck.GetPile(player).Cards.ToList();
                Func<CardModel, bool>? filter = p.Filter;
                List<CardModel> list = filter == null ? source.ToList() : source.Where(filter).ToList();
                Func<CardModel, int>? sortingOrder = p.SortingOrder;
                if (sortingOrder != null)
                {
                    list = list.OrderBy(sortingOrder).ToList();
                }
                return list;
            }
            case CardSelectEntry.Hand:
            {
                Func<CardModel, bool>? filter = p.Filter;
                return PileType.Hand.GetPile(player).Cards.Where(filter ?? (_ => true)).ToList();
            }
            case CardSelectEntry.HandForUpgrade:
                return PileType.Hand.GetPile(player).Cards.Where(c => c.IsUpgradable).ToList();
            default:
                return null;
        }
    }

    public static int FirstDifference(IReadOnlyList<CardModel> a, IReadOnlyList<CardModel> b)
    {
        int n = Math.Min(a.Count, b.Count);
        for (int i = 0; i < n; i++)
        {
            if (!ReferenceEquals(a[i], b[i]))
            {
                return i;
            }
        }
        return a.Count == b.Count ? -1 : n;
    }

    public static PlayerChoiceResult Encode(CapturedCardSelectPrompt p, IReadOnlyList<CardModel> raw, IReadOnlyList<CardModel> picked)
    {
        switch (p.InnerEntry)
        {
            case CardSelectEntry.ChooseACardScreen:
                return PlayerChoiceResult.FromIndex(picked.Count == 0 ? -1 : IndexIn(raw, picked[0]));
            case CardSelectEntry.SimpleGridForRewards:
            case CardSelectEntry.SimpleGrid:
            {
                var indexes = new List<int>(picked.Count);
                for (int i = 0; i < picked.Count; i++)
                {
                    indexes.Add(IndexIn(raw, picked[i]));
                }
                return PlayerChoiceResult.FromIndexes(indexes);
            }
            case CardSelectEntry.CombatPileFiltered:
            case CardSelectEntry.Hand:
                return PlayerChoiceResult.FromMutableCombatCards(picked);
            case CardSelectEntry.HandForUpgrade:
                return PlayerChoiceResult.FromMutableCombatCard(picked.Count == 0 ? null : picked[0]);
            case CardSelectEntry.DeckForUpgrade:
            case CardSelectEntry.DeckForTransformation:
            case CardSelectEntry.DeckForEnchantmentCards:
            case CardSelectEntry.DeckGeneric:
                return PlayerChoiceResult.FromMutableDeckCards(picked);
            default:
                throw new InvalidOperationException($"No remote PlayerChoiceResult encoding for {p.InnerEntry} ({p}).");
        }
    }

    private static int IndexIn(IReadOnlyList<CardModel> raw, CardModel card)
    {
        for (int i = 0; i < raw.Count; i++)
        {
            if (ReferenceEquals(raw[i], card))
            {
                return i;
            }
        }
        throw new InvalidOperationException("Picked card is not in the prompt's raw candidate list.");
    }

    /// <summary>
    /// Builds canonical deduplicated classes matching SpireHost.Driver.Combat.CanonicalCandidates.Build:
    /// uses <see cref="RunContext.CanonicalCardClasses"/> (ObsEncoder.CanonicalClasses) when available,
    /// falling back to <see cref="CardClassKey.Of"/> if no encoder provider is attached.
    /// </summary>
    public static void BuildCanonicalClasses(
        RunContext? ctx,
        IReadOnlyList<CardModel> raw,
        PileType pile,
        int seat,
        bool unpowered,
        out List<CardModel> options,
        out List<int>? counts,
        out List<List<CardModel>>? members)
    {
        if (raw.Count == 0 || ctx?.CanonicalCardClasses == null)
        {
            BuildLocalClasses(raw, out options, out counts, out members);
            return;
        }
        BuildWithProvider(ctx, ctx.CanonicalCardClasses, raw, pile, seat, unpowered, out options, out counts, out members);
    }

    public static void BuildLocalClasses(
        IReadOnlyList<CardModel> raw,
        out List<CardModel> options,
        out List<int>? counts,
        out List<List<CardModel>>? members)
    {
        var groups = new List<Group>(raw.Count);
        var byKey = new Dictionary<string, Group>(raw.Count, StringComparer.Ordinal);
        for (int i = 0; i < raw.Count; i++)
        {
            string key = CardClassKey.Of(raw[i]);
            if (!byKey.TryGetValue(key, out Group? g))
            {
                g = new Group { Key = key };
                byKey[key] = g;
                groups.Add(g);
            }
            g.Members.Add(raw[i]);
        }
        groups.Sort(static (a, b) => string.CompareOrdinal(a.Key, b.Key));
        options = new List<CardModel>(groups.Count);
        members = new List<List<CardModel>>(groups.Count);
        var sizes = new List<int>(groups.Count);
        bool anyMerged = false;
        for (int i = 0; i < groups.Count; i++)
        {
            options.Add(groups[i].Members[0]);
            members.Add(groups[i].Members);
            sizes.Add(groups[i].Members.Count);
            anyMerged |= groups[i].Members.Count > 1;
        }
        counts = anyMerged ? sizes : null;
    }

    private static void BuildWithProvider(
        RunContext ctx,
        CanonicalCardClasses provider,
        IReadOnlyList<CardModel> raw,
        PileType pile,
        int seat,
        bool unpowered,
        out List<CardModel> options,
        out List<int>? counts,
        out List<List<CardModel>>? members)
    {
        int n = raw.Count;
        var representatives = new List<CardModel>(n);
        var sizes = new List<int>(n);
        provider(ctx, raw, pile, seat, unpowered, representatives, sizes);
        int k = representatives.Count;
        if (k == 0 || sizes.Count != k)
        {
            BuildLocalClasses(raw, out options, out counts, out members);
            return;
        }

        int[] classOf = new int[n];
        Array.Fill(classOf, -1);
        int[] assigned = new int[k];
        for (int j = 0; j < k; j++)
        {
            int at = -1;
            for (int i = 0; i < n; i++)
            {
                if (ReferenceEquals(raw[i], representatives[j]))
                {
                    at = i;
                    break;
                }
            }
            if (at < 0 || classOf[at] >= 0)
            {
                BuildLocalClasses(raw, out options, out counts, out members);
                return;
            }
            classOf[at] = j;
            assigned[j] = 1;
        }

        if (k < n)
        {
            string[] repKeys = new string[k];
            for (int j = 0; j < k; j++)
            {
                repKeys[j] = CardClassKey.Of(representatives[j]);
            }
            var pair = new List<CardModel>(2);
            var pairClasses = new List<CardModel>(2);
            var pairCounts = new List<int>(2);
            for (int i = 0; i < n; i++)
            {
                if (classOf[i] >= 0)
                {
                    continue;
                }
                string key = CardClassKey.Of(raw[i]);
                int found = -1;
                for (int pass = 0; pass < 2 && found < 0; pass++)
                {
                    for (int j = 0; j < k; j++)
                    {
                        if (assigned[j] >= sizes[j] || (repKeys[j] == key) != (pass == 0))
                        {
                            continue;
                        }
                        pair.Clear();
                        pair.Add(representatives[j]);
                        pair.Add(raw[i]);
                        pairClasses.Clear();
                        pairCounts.Clear();
                        provider(ctx, pair, pile, seat, unpowered, pairClasses, pairCounts);
                        if (pairClasses.Count == 1 && pairCounts.Count == 1 && pairCounts[0] == 2)
                        {
                            found = j;
                            break;
                        }
                    }
                }
                if (found < 0)
                {
                    BuildLocalClasses(raw, out options, out counts, out members);
                    return;
                }
                classOf[i] = found;
                assigned[found]++;
            }
        }

        members = new List<List<CardModel>>(k);
        for (int j = 0; j < k; j++)
        {
            members.Add(new List<CardModel>(sizes[j]));
        }
        for (int i = 0; i < n; i++)
        {
            members[classOf[i]].Add(raw[i]);
        }
        options = new List<CardModel>(k);
        bool anyMerged = false;
        for (int j = 0; j < k; j++)
        {
            options.Add(members[j][0]);
            anyMerged |= sizes[j] > 1;
        }
        counts = anyMerged ? sizes : null;
    }
}

/// <summary>
/// Read-only Harmony instrumentation for all 15 CardSelectCmd.From* overloads,
/// CardSelectCmd.FromChooseABundleScreen, CardRewardAlternative.Generate, and
/// CrystalSphereMinigame.PlayMinigame.
/// </summary>
public static class CardSelectPromptCapture
{
    private static readonly AsyncLocal<CapturedCardSelectPrompt?> CurrentPrompt = new();
    private static readonly Dictionary<CardReward, IReadOnlyList<CardRewardAlternative>> AlternativesByReward = new();
    private static readonly Dictionary<ulong, CapturedBundlePrompt> PendingBundleByPlayer = new();
    private static Dictionary<Type, AbstractModel>? _modelsByType;
    private static long _serial;
    private static bool _installed;

    public static CapturedCardSelectPrompt? Current => CurrentPrompt.Value;

    /// <summary>Optional runtime gate (e.g. <c>() =&gt; SimMp.IsMultiplayer</c>) so solo runs bypass all capture hooks with zero overhead.</summary>
    public static Func<bool>? IsActiveGate;

    public static event Action<CrystalSphereMinigame>? OnCrystalPlayMinigame;
    public static event Action<CapturedCardSelectPrompt>? OnCardSelectPromptCreated;
    public static event Action<CapturedBundlePrompt>? OnBundlePromptCaptured;

    private static bool IsActive() => IsActiveGate == null || IsActiveGate();

    public static void ResetForNewRun()
    {
        CurrentPrompt.Value = null;
        AlternativesByReward.Clear();
        PendingBundleByPlayer.Clear();
    }

    public static bool TryGetCardRewardAlternatives(CardReward reward, out IReadOnlyList<CardRewardAlternative> alternatives) =>
        AlternativesByReward.TryGetValue(reward, out alternatives!);

    public static bool TryConsumeBundlePrompt(ulong playerNetId, uint choiceId, out CapturedBundlePrompt? bundle)
    {
        if (PendingBundleByPlayer.TryGetValue(playerNetId, out CapturedBundlePrompt? found))
        {
            PendingBundleByPlayer.Remove(playerNetId);
            if (found.ChoiceId == choiceId)
            {
                bundle = found;
                return true;
            }
        }
        bundle = null;
        return false;
    }

    public static void Install(Harmony harmony)
    {
        if (_installed)
        {
            return;
        }
        _installed = true;

        Type ctx = typeof(PlayerChoiceContext);
        Type prefs = typeof(CardSelectorPrefs);
        Type player = typeof(Player);
        Type cards = typeof(IReadOnlyList<CardModel>);

        // Exact 15 CardSelectCmd.From* overloads (FromDeckGeneric MUST be patched BEFORE FromDeckForRemoval!).
        PatchFrom(harmony, nameof(CardSelectCmd.FromChooseACardScreen), nameof(PreChooseACard),
            ctx, cards, player, typeof(bool));
        PatchFrom(harmony, nameof(CardSelectCmd.FromSimpleGridForRewards), nameof(PreSimpleGridForRewards),
            ctx, typeof(List<CardCreationResult>), player, prefs);
        PatchFrom(harmony, nameof(CardSelectCmd.FromSimpleGrid), nameof(PreSimpleGrid),
            ctx, cards, player, prefs);
        PatchFrom(harmony, nameof(CardSelectCmd.FromCombatPile), nameof(PreCombatPile),
            ctx, typeof(CardPile), player, prefs);
        PatchFrom(harmony, nameof(CardSelectCmd.FromCombatPile), nameof(PreCombatPileFiltered),
            ctx, typeof(CardPile), player, prefs, typeof(Func<CardModel, bool>));
        PatchFrom(harmony, nameof(CardSelectCmd.FromDeckForUpgrade), nameof(PreDeckForUpgrade),
            player, prefs);
        PatchFrom(harmony, nameof(CardSelectCmd.FromDeckForTransformation), nameof(PreDeckForTransformation),
            player, prefs, typeof(Func<CardModel, CardTransformation>));
        PatchFrom(harmony, nameof(CardSelectCmd.FromDeckForEnchantment), nameof(PreDeckForEnchantment),
            player, typeof(EnchantmentModel), typeof(int), prefs);
        PatchFrom(harmony, nameof(CardSelectCmd.FromDeckForEnchantment), nameof(PreDeckForEnchantmentFiltered),
            player, typeof(EnchantmentModel), typeof(int), typeof(Func<CardModel?, bool>), prefs);
        PatchFrom(harmony, nameof(CardSelectCmd.FromDeckForEnchantment), nameof(PreDeckForEnchantmentCards),
            cards, typeof(EnchantmentModel), typeof(int), prefs);
        PatchFrom(harmony, nameof(CardSelectCmd.FromDeckGeneric), nameof(PreDeckGeneric),
            player, prefs, typeof(Func<CardModel, bool>), typeof(Func<CardModel, int>));
        PatchFrom(harmony, nameof(CardSelectCmd.FromDeckForRemoval), nameof(PreDeckForRemoval),
            player, prefs, typeof(Func<CardModel, bool>));
        PatchFrom(harmony, nameof(CardSelectCmd.FromHand), nameof(PreHand),
            ctx, player, prefs, typeof(Func<CardModel, bool>), typeof(AbstractModel));
        PatchFrom(harmony, nameof(CardSelectCmd.FromHandForDiscard), nameof(PreHandForDiscard),
            ctx, player, prefs, typeof(Func<CardModel, bool>), typeof(AbstractModel));
        PatchFrom(harmony, nameof(CardSelectCmd.FromHandForUpgrade), nameof(PreHandForUpgrade),
            ctx, player, typeof(AbstractModel));

        // Bundle capture (Scroll Boxes)
        MethodInfo? bundleMethod = AccessTools.Method(typeof(CardSelectCmd), nameof(CardSelectCmd.FromChooseABundleScreen));
        if (bundleMethod != null)
        {
            harmony.Patch(bundleMethod, prefix: new HarmonyMethod(typeof(CardSelectPromptCapture), nameof(PreChooseABundle)));
        }

        // CardRewardAlternative.Generate capture (initial + post-reroll refresh)
        MethodInfo? altGen = AccessTools.Method(typeof(CardRewardAlternative), nameof(CardRewardAlternative.Generate));
        if (altGen != null)
        {
            harmony.Patch(altGen, postfix: new HarmonyMethod(typeof(CardSelectPromptCapture), nameof(PostAlternativesGenerated)));
        }

        // CrystalSphereMinigame.PlayMinigame capture (for remote AI partner owners)
        MethodInfo? crystalPlay = AccessTools.Method(typeof(CrystalSphereMinigame), nameof(CrystalSphereMinigame.PlayMinigame));
        if (crystalPlay != null)
        {
            harmony.Patch(crystalPlay, prefix: new HarmonyMethod(typeof(CardSelectPromptCapture), nameof(PreCrystalPlay)));
        }
    }

    private static void PatchFrom(Harmony harmony, string method, string prefix, params Type[] signature)
    {
        MethodInfo? target = AccessTools.Method(typeof(CardSelectCmd), method, signature);
        if (target == null)
        {
            return;
        }
        harmony.Patch(
            target,
            prefix: new HarmonyMethod(typeof(CardSelectPromptCapture), prefix),
            postfix: new HarmonyMethod(typeof(CardSelectPromptCapture), nameof(PostFrom)));
    }

    private static CapturedCardSelectPrompt Enter(CardSelectEntry entry, Player? player, out CardSelectCaptureScope scope)
    {
        CapturedCardSelectPrompt? previous = CurrentPrompt.Value;
        CapturedCardSelectPrompt prompt;
        bool created;
        if (previous != null && !previous.Asked && previous.Task == null
            && (previous.AwaitingInner == entry || previous.AwaitingInner2 == entry)
            && (player == null || ReferenceEquals(previous.Player, player)))
        {
            prompt = previous;
            prompt.AwaitingInner = CardSelectEntry.None;
            prompt.AwaitingInner2 = CardSelectEntry.None;
            created = false;
        }
        else
        {
            prompt = new CapturedCardSelectPrompt { Serial = Interlocked.Increment(ref _serial), Entry = entry };
            if (player != null)
            {
                prompt.Player = player;
            }
            created = true;
        }
        prompt.InnerEntry = entry;
        scope = new CardSelectCaptureScope { Prompt = prompt, Previous = previous, Created = created };
        CurrentPrompt.Value = prompt;
        return prompt;
    }

    private static void PostFrom(object __result, CardSelectCaptureScope? __state)
    {
        if (__state == null)
        {
            return;
        }
        if (__state.Created)
        {
            __state.Prompt.Task = __result as Task;
            OnCardSelectPromptCreated?.Invoke(__state.Prompt);
        }
        CurrentPrompt.Value = __state.Previous;
    }

    private static void SetContext(CapturedCardSelectPrompt p, PlayerChoiceContext? context, AbstractModel? explicitSource)
    {
        p.ChoiceContext = context;
        p.ContextKind = KindOf(context, p.Player);
        AbstractModel? source = explicitSource ?? context?.LastInvolvedModel;
        if (source == null)
        {
            source = context switch
            {
                HookPlayerChoiceContext hook => hook.Source,
                BranchingPlayerChoiceContext branching => branching.Source,
                _ => null,
            };
        }
        if (source != null)
        {
            p.SourceModel = source;
        }
    }

    private static ChoiceContextKind KindOf(PlayerChoiceContext? context, Player? chooser)
    {
        for (int depth = 0; depth < 8; depth++)
        {
            switch (context)
            {
                case null:
                    return ChoiceContextKind.None;
                case GameActionPlayerChoiceContext:
                    return ChoiceContextKind.GameAction;
                case HookPlayerChoiceContext:
                    return ChoiceContextKind.Hook;
                case BlockingPlayerChoiceContext:
                    return ChoiceContextKind.Blocking;
                case BranchingPlayerChoiceContext branching:
                {
                    PlayerChoiceContext original = branching._originalContext;
                    if (branching._createdContext != null)
                    {
                        return ChoiceContextKind.Hook;
                    }
                    if (!original.OwnerId.HasValue || !original.GameActionType.HasValue || chooser == null || chooser.NetId == original.OwnerId)
                    {
                        context = original;
                        continue;
                    }
                    return ChoiceContextKind.Hook;
                }
                default:
                    return ChoiceContextKind.Other;
            }
        }
        return ChoiceContextKind.Other;
    }

    private static void SetPrefs(CapturedCardSelectPrompt p, CardSelectorPrefs prefs)
    {
        p.HasPrefs = true;
        p.Prefs = prefs;
        p.ExpectMin = prefs.MinSelect;
        p.ExpectMax = prefs.MaxSelect;
    }

    private static Dictionary<Type, AbstractModel> ModelsByType()
    {
        if (_modelsByType != null)
        {
            return _modelsByType;
        }
        var map = new Dictionary<Type, AbstractModel>();
        foreach (AbstractModel m in ModelDb.All)
        {
            if (m is RelicModel or EventModel or CardModel or PowerModel or PotionModel)
            {
                map.TryAdd(m.GetType(), m);
            }
        }
        _modelsByType = map;
        return map;
    }

    private static AbstractModel? InferDeckSourceModel(Player? player, AbstractModel? hint = null)
    {
        if (hint != null)
        {
            return hint;
        }
        try
        {
            Dictionary<Type, AbstractModel> models = ModelsByType();
            StackFrame[] frames = new StackTrace(false).GetFrames();
            for (int i = 0; i < frames.Length; i++)
            {
                Type? t = frames[i].GetMethod()?.DeclaringType;
                if (t == null)
                {
                    continue;
                }
                while (t.DeclaringType != null)
                {
                    t = t.DeclaringType;
                }
                if (t == typeof(CardSelectPromptCapture) || t == typeof(CardSelectCmd))
                {
                    continue;
                }
                if (typeof(RestSiteOption).IsAssignableFrom(t) || typeof(MerchantEntry).IsAssignableFrom(t) || typeof(Reward).IsAssignableFrom(t))
                {
                    return null;
                }
                if (models.TryGetValue(t, out AbstractModel? found))
                {
                    return found;
                }
            }
            if (player?.RunState?.CurrentRoom is EventRoom)
            {
                EventModel? ev = RunManager.Instance?.EventSynchronizer?.GetEventForPlayer(player);
                if (ev != null)
                {
                    return ev;
                }
            }
        }
        catch
        {
        }
        return null;
    }

    // ---- 15 CardSelectCmd.From* prefixes (parameter names match sts2.dll exactly) ----

    private static void PreChooseACard(PlayerChoiceContext context, IReadOnlyList<CardModel> cards, Player player, bool canSkip, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.ChooseACardScreen, player, out __state);
        p.Kind = CardSelectKind.ChooseACard;
        p.CanSkip = canSkip;
        p.GivenCards = cards;
        p.ExpectMin = 0;
        p.ExpectMax = 1;
        SetContext(p, context, null);
    }

    private static void PreSimpleGridForRewards(PlayerChoiceContext context, List<CardCreationResult> cards, Player player, CardSelectorPrefs prefs, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.SimpleGridForRewards, player, out __state);
        p.Kind = CardSelectKind.SimpleGridRewards;
        p.GivenResults = cards;
        SetPrefs(p, prefs);
        SetContext(p, context, null);
    }

    private static void PreSimpleGrid(PlayerChoiceContext context, IReadOnlyList<CardModel> cardsIn, Player player, CardSelectorPrefs prefs, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.SimpleGrid, player, out __state);
        p.Kind = CardSelectKind.SimpleGrid;
        p.GivenCards = cardsIn;
        SetPrefs(p, prefs);
        SetContext(p, context, null);
    }

    private static void PreCombatPile(PlayerChoiceContext context, CardPile pile, Player player, CardSelectorPrefs prefs, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.CombatPile, player, out __state);
        p.Kind = CardSelectKind.CombatPile;
        p.Pile = pile;
        p.PileType = pile?.Type;
        SetPrefs(p, prefs);
        SetContext(p, context, null);
        p.AwaitingInner = CardSelectEntry.CombatPileFiltered;
    }

    private static void PreCombatPileFiltered(PlayerChoiceContext context, CardPile pile, Player player, CardSelectorPrefs prefs, Func<CardModel, bool>? filter, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.CombatPileFiltered, player, out __state);
        p.Kind = CardSelectKind.CombatPile;
        p.Pile = pile;
        p.PileType = pile?.Type;
        p.HasFilter = filter != null && p.Entry == CardSelectEntry.CombatPileFiltered;
        p.Filter = p.HasFilter ? filter : null;
        SetPrefs(p, prefs);
        SetContext(p, context, null);
    }

    private static void PreDeckForUpgrade(Player player, CardSelectorPrefs prefs, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.DeckForUpgrade, player, out __state);
        p.Kind = CardSelectKind.DeckUpgrade;
        p.PileType = PileType.Deck;
        SetPrefs(p, prefs);
        p.SourceModel ??= InferDeckSourceModel(player);
    }

    private static void PreDeckForTransformation(Player player, CardSelectorPrefs prefs, Func<CardModel, CardTransformation>? cardToTransformation, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.DeckForTransformation, player, out __state);
        p.Kind = CardSelectKind.DeckTransform;
        p.PileType = PileType.Deck;
        p.CardToTransformation = cardToTransformation;
        SetPrefs(p, prefs);
        p.SourceModel ??= InferDeckSourceModel(player, cardToTransformation?.Target as AbstractModel);
    }

    private static void PreDeckForEnchantment(Player player, EnchantmentModel enchantment, int amount, CardSelectorPrefs prefs, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.DeckForEnchantment, player, out __state);
        p.Kind = CardSelectKind.DeckEnchant;
        p.PileType = PileType.Deck;
        p.Enchantment = enchantment;
        p.EnchantmentAmount = amount;
        SetPrefs(p, prefs);
        p.SourceModel ??= InferDeckSourceModel(player) ?? enchantment;
        p.AwaitingInner = CardSelectEntry.DeckForEnchantmentFiltered;
    }

    private static void PreDeckForEnchantmentFiltered(Player player, EnchantmentModel enchantment, int amount, Func<CardModel?, bool>? additionalFilter, CardSelectorPrefs prefs, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.DeckForEnchantmentFiltered, player, out __state);
        p.Kind = CardSelectKind.DeckEnchant;
        p.PileType = PileType.Deck;
        p.Enchantment = enchantment;
        p.EnchantmentAmount = amount;
        p.HasFilter = additionalFilter != null;
        SetPrefs(p, prefs);
        p.SourceModel ??= InferDeckSourceModel(player) ?? enchantment;
        p.AwaitingInner = CardSelectEntry.DeckForEnchantmentCards;
    }

    private static void PreDeckForEnchantmentCards(IReadOnlyList<CardModel> cards, EnchantmentModel enchantment, int amount, CardSelectorPrefs prefs, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        Player? owner = cards != null && cards.Count > 0 ? cards[0].Owner : null;
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.DeckForEnchantmentCards, owner, out __state);
        p.Kind = CardSelectKind.DeckEnchant;
        p.PileType = PileType.Deck;
        p.Enchantment = enchantment;
        p.EnchantmentAmount = amount;
        p.GivenCards = cards;
        SetPrefs(p, prefs);
        p.SourceModel ??= InferDeckSourceModel(owner) ?? enchantment;
    }

    private static void PreDeckForRemoval(Player player, CardSelectorPrefs prefs, Func<CardModel, bool>? filter, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.DeckForRemoval, player, out __state);
        p.Kind = CardSelectKind.DeckRemoval;
        p.PileType = PileType.Deck;
        p.HasFilter = filter != null;
        SetPrefs(p, prefs);
        p.SourceModel ??= InferDeckSourceModel(player);
        p.AwaitingInner = CardSelectEntry.DeckGeneric;
    }

    private static void PreDeckGeneric(Player player, CardSelectorPrefs prefs, Func<CardModel, bool>? filter, Func<CardModel, int>? sortingOrder, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.DeckGeneric, player, out __state);
        if (p.Entry == CardSelectEntry.DeckGeneric)
        {
            p.Kind = CardSelectKind.DeckGeneric;
            p.HasFilter = filter != null;
        }
        p.Filter = filter;
        p.SortingOrder = sortingOrder;
        p.PileType = PileType.Deck;
        SetPrefs(p, prefs);
        p.SourceModel ??= InferDeckSourceModel(player);
    }

    private static void PreHand(PlayerChoiceContext context, Player player, CardSelectorPrefs prefs, Func<CardModel, bool>? filter, AbstractModel source, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.Hand, player, out __state);
        if (p.Entry == CardSelectEntry.Hand)
        {
            p.Kind = CardSelectKind.Hand;
        }
        p.PileType = PileType.Hand;
        p.HasFilter = filter != null;
        p.Filter = filter;
        SetPrefs(p, prefs);
        SetContext(p, context, source);
    }

    private static void PreHandForDiscard(PlayerChoiceContext context, Player player, CardSelectorPrefs prefs, Func<CardModel, bool>? filter, AbstractModel source, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.HandForDiscard, player, out __state);
        p.Kind = CardSelectKind.HandDiscard;
        p.PileType = PileType.Hand;
        p.HasFilter = filter != null;
        p.Filter = filter;
        SetPrefs(p, prefs);
        SetContext(p, context, source);
        p.AwaitingInner = CardSelectEntry.Hand;
    }

    private static void PreHandForUpgrade(PlayerChoiceContext context, Player player, AbstractModel source, out CardSelectCaptureScope? __state)
    {
        if (!IsActive()) { __state = null; return; }
        CapturedCardSelectPrompt p = Enter(CardSelectEntry.HandForUpgrade, player, out __state);
        p.Kind = CardSelectKind.HandUpgrade;
        p.PileType = PileType.Hand;
        p.ExpectMin = 1;
        p.ExpectMax = 1;
        SetContext(p, context, source);
    }

    // ---- Bundle, CardRewardAlternative, CrystalSphere ----

    private static void PreChooseABundle(Player player, IReadOnlyList<IReadOnlyList<CardModel>> bundles, bool canSkip)
    {
        if (!IsActive())
        {
            return;
        }
        try
        {
            RunManager? rm = RunManager.Instance;
            RunState? run = rm?.DebugOnlyGetState();
            if (rm == null || run == null || player == null)
            {
                return;
            }
            int seat = -1;
            for (int i = 0; i < run.Players.Count; i++)
            {
                if (ReferenceEquals(run.Players[i], player))
                {
                    seat = i;
                    break;
                }
            }
            if (seat < 0)
            {
                return;
            }
            IReadOnlyList<uint> ids = rm.PlayerChoiceSynchronizer.ChoiceIds;
            uint expectedChoiceId = seat < ids.Count ? ids[seat] : 0u;
            var captured = new CapturedBundlePrompt
            {
                Player = player,
                Bundles = bundles,
                CanSkip = canSkip,
                ChoiceId = expectedChoiceId,
            };
            PendingBundleByPlayer[player.NetId] = captured;
            OnBundlePromptCaptured?.Invoke(captured);
        }
        catch
        {
        }
    }

    private static void PostAlternativesGenerated(CardReward cardReward, IReadOnlyList<CardRewardAlternative> __result)
    {
        if (!IsActive())
        {
            return;
        }
        if (cardReward != null && __result != null)
        {
            AlternativesByReward[cardReward] = __result;
        }
    }

    private static void PreCrystalPlay(CrystalSphereMinigame __instance)
    {
        if (!IsActive())
        {
            return;
        }
        if (__instance != null)
        {
            OnCrystalPlayMinigame?.Invoke(__instance);
        }
    }
}
