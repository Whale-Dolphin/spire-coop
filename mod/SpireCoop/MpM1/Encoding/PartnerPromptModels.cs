// PartnerPromptModels.cs -- typed pending prompt state models and read-only decision state
// abstraction shared by ClientDecisionBuilder, PartnerChoiceResolver, and offline parity tests.
//
// Zero GodotSharp dependency: directly usable in headless SpireHost decision-parity testing.

using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using Sts2AiMp.Mod.Patches;

namespace Sts2AiMp.Mod.Encoding;

/// <summary>
/// Active reward screen of an AI partner seat (mirrors SpireHost RemoteRewardScreen).
/// </summary>
public sealed class PartnerRewardScreen
{
    public RewardsSet Set = null!;
    public Player Player = null!;
    public int Seat;
    public bool Terminal;
    public RunLocation OfferedAt;
    public Reward? Taking;
    public readonly RewardContext Context = new();
}

/// <summary>
/// Pending CardReward prompt awaiting a PlayerChoiceMessage (mirrors SpireHost RemoteCardRewardFrame).
/// </summary>
public sealed class PendingCardRewardPrompt
{
    public readonly CardReward Reward;
    public readonly int Seat;
    public readonly uint ChoiceId;
    public readonly IReadOnlyList<CardRewardAlternative> Alternatives;
    public readonly CardRewardContext Context = new();
    public int StepSerial;

    public PendingCardRewardPrompt(CardReward reward, int seat, uint choiceId, IReadOnlyList<CardRewardAlternative> alternatives)
    {
        Reward = reward;
        Seat = seat;
        ChoiceId = choiceId;
        Alternatives = alternatives;
    }
}

/// <summary>
/// Pending CardSelect prompt awaiting one or more model picks before sending PlayerChoiceMessage
/// (mirrors SpireHost CardSelectFrame).
/// </summary>
public sealed class PendingCardSelectPrompt
{
    public readonly CapturedCardSelectPrompt Prompt;
    public readonly int Seat;
    public readonly uint ChoiceId;
    public readonly List<CardModel> Raw;
    public readonly List<CardModel> Options;
    public readonly List<int>? Counts;
    public readonly List<List<CardModel>>? Members;
    public readonly CardSelectRules Rules;
    public readonly CardSelectContext Context = new();
    public int StepSerial;

    public PendingCardSelectPrompt(
        RunContext? ctx,
        CapturedCardSelectPrompt prompt,
        int seat,
        uint choiceId,
        List<CardModel> raw)
    {
        Prompt = prompt;
        Seat = seat;
        ChoiceId = choiceId;
        Raw = raw;

        int n = raw.Count;
        if (RemoteCardCandidateBuilder.MergesCandidates(prompt.Kind))
        {
            bool unpowered = prompt.HasPrefs && prompt.Prefs.UnpoweredPreviews;
            RemoteCardCandidateBuilder.BuildCanonicalClasses(
                ctx, raw, prompt.PileType ?? PileType.None, seat, unpowered,
                out Options, out Counts, out Members);
        }
        else
        {
            Options = raw;
            Counts = null;
            Members = null;
            if ((prompt.Kind == CardSelectKind.SimpleGrid || prompt.Kind == CardSelectKind.SimpleGridRewards)
                && prompt.HasPrefs && prompt.Prefs.Comparison != null && n > 1)
            {
                var shown = new List<CardModel>(raw);
                shown.Sort(prompt.Prefs.Comparison);
                Options = shown;
                Context.SortedByComparison = true;
            }
        }

        Rules = CardSelectRules.Compute(prompt, n);

        Context.Kind = prompt.Kind;
        Context.Player = prompt.Player;
        Context.Options = Options;
        Context.OptionCounts = Counts;
        Context.MinSelect = Rules.ContextMin;
        Context.MaxSelect = Rules.ContextMax;
        Context.Cancelable = Rules.Cancelable;
        Context.CanSkip = Rules.ZeroAllowed;
        Context.RequireManualConfirmation = Rules.NeedConfirm;
        Context.Prefs = prompt.HasPrefs ? prompt.Prefs : null;
        Context.SourceModel = prompt.SourceModel;
        Context.Pile = prompt.PileType;
        Context.Entry = prompt.Entry;
        Context.ContextKind = prompt.ContextKind;
        Context.RawMin = prompt.ExpectMin;
        Context.RawMax = prompt.ExpectMax;
        Context.InstanceCount = n;
        Context.Merged = Counts != null;
        Context.OptionPicked = new int[Options.Count];
        Context.Enchantment = prompt.Enchantment;
        Context.EnchantmentAmount = prompt.EnchantmentAmount;
        Context.CardToTransformation = prompt.CardToTransformation;

        if (prompt.HasPrefs && prompt.Prefs.Prompt != null)
        {
            Context.PromptTable = prompt.Prefs.Prompt.LocTable ?? "";
            Context.PromptKey = prompt.Prefs.Prompt.LocEntryKey ?? "";
        }
        else if (prompt.Kind == CardSelectKind.ChooseACard)
        {
            Context.PromptTable = "gameplay_ui";
            Context.PromptKey = "CHOOSE_CARD_HEADER";
        }
        else if (prompt.Kind == CardSelectKind.HandUpgrade)
        {
            Context.PromptTable = "gameplay_ui";
            Context.PromptKey = "CHOOSE_CARD_UPGRADE_HEADER";
        }
    }

    /// <summary>
    /// Applies one model action to this multi-select state machine.
    /// Returns true when selection is finished and <paramref name="finalPicked"/> should be encoded
    /// into a PlayerChoiceMessage.
    /// </summary>
    public bool TryApplyAction(LegalAction action, out CardModel[] finalPicked)
    {
        StepSerial++;
        switch (action.Verb)
        {
            case Verb.SelectCard:
            {
                int ordinal = action.Source.Index;
                if ((uint)ordinal >= (uint)Options.Count)
                {
                    finalPicked = Array.Empty<CardModel>();
                    return false;
                }
                int already = Context.OptionPicked[ordinal];
                int size = Counts != null ? Counts[ordinal] : 1;
                if (already >= size)
                {
                    finalPicked = Array.Empty<CardModel>();
                    return false;
                }
                CardModel instance = Members != null ? Members[ordinal][already] : Options[ordinal];
                Context.OptionPicked[ordinal] = already + 1;
                Context.PickedOrdinals.Add(ordinal);
                Context.Picked.Add(instance);
                if (Context.Picked.Count >= Rules.EffMax && !Rules.NeedConfirm)
                {
                    finalPicked = Context.Picked.ToArray();
                    return true;
                }
                finalPicked = Array.Empty<CardModel>();
                return false;
            }
            case Verb.ConfirmSelection:
                finalPicked = Context.Picked.ToArray();
                return true;
            case Verb.Skip:
            case Verb.Cancel:
                finalPicked = Array.Empty<CardModel>();
                return true;
            default:
                finalPicked = Array.Empty<CardModel>();
                return false;
        }
    }
}

/// <summary>
/// Pending Bundle prompt awaiting PlayerChoiceMessage (mirrors SpireHost BundleFrame).
/// </summary>
public sealed class PendingBundlePrompt
{
    public readonly Player Player;
    public readonly int Seat;
    public readonly uint ChoiceId;
    public readonly IReadOnlyList<IReadOnlyList<CardModel>> Bundles;
    public readonly bool CanSkip;
    public readonly BundleContext Context;
    public int StepSerial;

    public PendingBundlePrompt(Player player, int seat, uint choiceId, IReadOnlyList<IReadOnlyList<CardModel>> bundles, bool canSkip)
    {
        Player = player;
        Seat = seat;
        ChoiceId = choiceId;
        Bundles = bundles;
        CanSkip = canSkip;
        Context = new BundleContext { Player = player, Bundles = bundles, CanSkip = canSkip };
    }
}

/// <summary>
/// Pending Crystal Sphere minigame for a remote AI partner (mirrors SpireHost CrystalFrame).
/// </summary>
public sealed class PendingCrystalPrompt
{
    public readonly CrystalSphereMinigame Minigame;
    public readonly int Seat;
    public readonly CrystalContext Context;
    public bool ClickInFlight;
    public int StepSerial;

    public PendingCrystalPrompt(CrystalSphereMinigame minigame, int seat)
    {
        Minigame = minigame;
        Seat = seat;
        Context = new CrystalContext { Minigame = minigame };
    }
}

/// <summary>
/// Read-only state provider consumed by <see cref="ClientDecisionBuilder"/>.
/// Implemented by the live mod controller and by the headless SpireHost parity test harness.
/// </summary>
public interface IPartnerDecisionState
{
    PendingCardSelectPrompt? GetPendingCardSelect(int seat);
    PendingCardRewardPrompt? GetPendingCardReward(int seat);
    PendingBundlePrompt? GetPendingBundle(int seat);
    PendingCrystalPrompt? GetPendingCrystal(int seat);
    PartnerRewardScreen? GetTopRewardScreen(int seat);
    bool TryAutoCloseCompletedRewardScreen(int seat, RewardsSetSynchronizer rss);

    bool HasSeatProceeded(int seat);
    int GetRestSuccesses(int seat);
    bool HasOpenedTreasureChest(int seat);
    bool IsTreasureAwardFinished();
    bool IsTreasureEmpty();
    IReadOnlyList<RelicModel> GetTreasureAwarded();
    int GetTreasureGold(int seat);
    bool HasVotedTreasure(int seat, out int voteIndex);
    bool IsPotionPendingDiscard(PotionModel potion);
    bool TryGetOpenedCardReward(ulong playerNetId, out CardReward? reward);
    bool IsRewardDeclined(int seat, Reward reward) => false;
}
