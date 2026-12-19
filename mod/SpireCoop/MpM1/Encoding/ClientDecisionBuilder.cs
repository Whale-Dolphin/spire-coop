// ClientDecisionBuilder.cs -- builds SpireHost.Driver.Decision objects for live STS2 client states
// across all 11 multiplayer DecisionKinds (Combat, Map, Reward, CardReward, CardSelect, Event,
// Shop, Rest, Treasure, Bundle, Crystal) + out-of-combat potions, and collects fair-play teammate
// private options for comm_mode.
//
// Action enumeration and legality rules mirror SpireHost (MIT License, Copyright (c) 2026 YuuLuo)
// so legal action sets, indices, and canonical sort order match training 1-to-1.
//
// Zero GodotSharp dependency: directly callable from headless SpireHost offline parity tests.

using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Combat;
using Sts2AiMp.Core.Perspective;
using Sts2AiMp.Core.Protocol;

namespace Sts2AiMp.Mod.Encoding;

public sealed class ClientDecisionBuilder
{
    private const string RerollOptionId = "REROLL";

    private readonly IPartnerDecisionState _state;
#if !PARITY_HARNESS
    private readonly HookCache _hooks = new();
#endif

    public ClientDecisionBuilder(IPartnerDecisionState state)
    {
        _state = state;
    }

    /// <summary>
    /// Builds a nested/pending prompt decision (<see cref="DecisionKind.CardSelect"/>,
    /// <see cref="DecisionKind.Bundle"/>, <see cref="DecisionKind.CardReward"/>, or
    /// <see cref="DecisionKind.Crystal"/>) for <paramref name="seat"/> if one is active.
    /// Must be checked BEFORE <c>IsHostQueueIdle()</c> because combat/hook prompts pause the
    /// currently executing action until <c>PlayerChoiceMessage</c> arrives.
    /// </summary>
    public Decision? BuildPendingPromptForSeat(RunContext ctx, int seat)
    {
        RunState? run = ctx.Run;
        if (run == null || seat < 0 || seat >= run.Players.Count)
        {
            return null;
        }

        if (_state.GetPendingCardSelect(seat) is { } cardSelect)
        {
            return BuildCardSelectDecision(ctx, CombatManager.Instance, cardSelect);
        }
        if (_state.GetPendingBundle(seat) is { } bundle)
        {
            return BuildBundleDecision(ctx, bundle);
        }
        if (_state.GetPendingCardReward(seat) is { } cardReward)
        {
            return BuildCardRewardDecision(ctx, cardReward);
        }
        if (_state.GetPendingCrystal(seat) is { } crystal && !crystal.ClickInFlight)
        {
            return BuildCrystalDecision(ctx, crystal);
        }
        return null;
    }

    /// <summary>
    /// Builds a room-level or combat <see cref="Decision"/> for <paramref name="seat"/> when the
    /// host action queue is idle (or returns null if the seat currently has no actionable decision).
    /// </summary>
    public Decision? BuildForSeat(RunContext ctx, int seat, int localSeat = -1)
    {
        Decision? pending = BuildPendingPromptForSeat(ctx, seat);
        if (pending != null)
        {
            return pending;
        }

        RunState? run = ctx.Run;
        if (run == null || seat < 0 || seat >= run.Players.Count)
        {
            return null;
        }
        Player player = run.Players[seat];
        CombatManager cm = CombatManager.Instance;
        RunManager rm = ctx.RunManager;

        // 1. Combat decision (exact CombatReadiness + CombatHandler.Enumerate legality)
        if (cm.IsInProgress && run.CurrentRoom is CombatRoom)
        {
            return BuildCombatDecision(ctx, cm, rm, run, seat, localSeat);
        }

        // 2. Active reward screen overlay for this seat (takes precedence over room screen)
        if (rm.RewardsSetSynchronizer is { } rss)
        {
            while (_state.TryAutoCloseCompletedRewardScreen(seat, rss))
            {
            }
            if (_state.GetTopRewardScreen(seat) is { } rewardScreen)
            {
                return BuildRewardDecision(ctx, rm, run, seat, player, rewardScreen, rss);
            }
        }

        // 3. Map voting when room is MapRoom or seat already proceeded from its room
        AbstractRoom? room = run.CurrentRoom;
        if (room is MapRoom || _state.HasSeatProceeded(seat))
        {
            return BuildMapDecision(ctx, rm, run, seat, player);
        }

        // 4. Out-of-combat room screens
        if (room is RestSiteRoom && rm.RestSiteSynchronizer is { } rs)
        {
            return BuildRestDecision(ctx, rm, run, seat, player, rs);
        }
        if (room is MerchantRoom && rm.MerchantSynchronizer is { } ms)
        {
            return BuildShopDecision(ctx, rm, run, seat, player, ms);
        }
        if (room is EventRoom && rm.EventSynchronizer is { } es)
        {
            return BuildEventDecision(ctx, rm, run, seat, player, es);
        }
        if (room is TreasureRoom tr && rm.TreasureRoomRelicSynchronizer is { } ts)
        {
            return BuildTreasureDecision(ctx, rm, run, seat, player, tr, ts);
        }

        return null;
    }

    // =========================================================================
    //  1. COMBAT (mirrors SpireHost.Driver.Combat/CombatHandler.cs)
    // =========================================================================

    public Decision? BuildCombatDecision(RunContext ctx, CombatManager cm, RunManager rm, RunState run, int targetSeat, int localSeat = -1)
    {
        if (CombatReadiness.Engine(cm, rm, out CombatState? state) != NotReady.Ready || state == null)
        {
            return null;
        }
        Player targetPlayer = run.Players[targetSeat];
        NotReady seatWhy = CombatReadiness.Seat(cm, rm, targetPlayer, isLocalSeat: IsLocalSeat(targetSeat, localSeat));
        if (seatWhy != NotReady.Ready)
        {
            return null;
        }

        var info = new CombatContext { State = state };
        List<Creature> allies = state._allies;
        List<Creature> enemies = state._enemies;
        info.AllyCount = allies.Count;
        for (int i = 0; i < allies.Count; i++)
        {
            info.Creatures.Add(allies[i]);
            info.Hittable.Add(0);
        }
        for (int i = 0; i < enemies.Count; i++)
        {
            info.Creatures.Add(enemies[i]);
            info.Hittable.Add(0);
        }

        var d = new Decision(DecisionKind.Combat, source: null, actingSeat: 0, context: info)
        {
            Episode = ctx,
        };
        int actingCount = 0;
        int lastActingSeat = -1;
#if !PARITY_HARNESS
        _hooks.Begin(state);
        try
        {
#endif
            for (int s = 0; s < run.Players.Count; s++)
            {
                Player p = run.Players[s];
                CombatSeatInfo si = info.SeatSlot(s, p);
                NotReady why = CombatReadiness.Seat(cm, rm, p, isLocalSeat: IsLocalSeat(s, localSeat));
                si.State = why;
                si.ReadyToEndTurn = why == NotReady.ReadyToEndTurn;
                if (why != NotReady.Ready)
                {
                    continue;
                }
                int before = d.Actions.Count;
                EnumerateCombatSeat(rm, info, si, d, ctx);
                if (d.Actions.Count > before)
                {
                    actingCount++;
                    lastActingSeat = s;
                }
            }
#if !PARITY_HARNESS
        }
        finally
        {
            _hooks.End();
        }
#endif

        if (d.Actions.Count == 0)
        {
            return null;
        }
        d.ActingSeat = actingCount == 1 ? lastActingSeat : -1;
        d.SealForTest();
        return d;
    }

    private static bool IsLocalSeat(int seat, int explicitLocalSeat) =>
        explicitLocalSeat >= 0 ? seat == explicitLocalSeat : seat == 0;

    /// <summary>
    /// Resolves the local human seat index from <see cref="LocalContext.NetId"/>.
    /// Must be called OUTSIDE <see cref="RunWithSeatContext{T}"/>.
    /// </summary>
    public static int ResolveLocalSeat(RunState run)
    {
        ulong? myId = LocalContext.NetId;
        if (myId.HasValue)
        {
            for (int i = 0; i < run.Players.Count; i++)
            {
                if (run.Players[i].NetId == myId.Value)
                {
                    return i;
                }
            }
        }
        return 0;
    }

    private void EnumerateCombatSeat(RunManager rm, CombatContext info, CombatSeatInfo seat, Decision d, RunContext ctx)
    {
        int s = seat.Seat;
        Player player = seat.Player;
        Creature self = player.Creature;
        List<Creature> creatures = info.Creatures;
        int allyCount = info.AllyCount;

        IReadOnlyList<CardModel> hand = player.PlayerCombatState!.Hand.Cards;
        for (int i = 0; i < hand.Count; i++)
        {
            CardModel card = hand[i];
#if !PARITY_HARNESS
            bool playable = _hooks.CanPlay(card, out UnplayableReason reason, out AbstractModel? preventer);
#else
            bool playable = card.CanPlay(out UnplayableReason reason, out AbstractModel? preventer);
#endif
            seat.HandPlayable.Add(playable);
            seat.HandReason.Add(reason);
            seat.HandPreventer.Add(preventer);
            if (!playable)
            {
                continue;
            }
            GameRef source = GameRef.OfCard(card, i);
            switch (card.TargetType)
            {
                case TargetType.AnyEnemy:
                    for (int c = allyCount; c < creatures.Count; c++)
                    {
                        Creature target = creatures[c];
                        if (card.IsValidTarget(target) && IsHittable(info, c))
                        {
                            d.Add(Verb.PlayCard, s, source, GameRef.OfCreature(target, c));
                        }
                    }
                    break;
                case TargetType.AnyAlly:
                    for (int c = 0; c < allyCount; c++)
                    {
                        Creature target = creatures[c];
                        if (target.IsPlayer && !ReferenceEquals(target, self) && card.IsValidTarget(target) && IsHittable(info, c))
                        {
                            d.Add(Verb.PlayCard, s, source, GameRef.OfCreature(target, c));
                        }
                    }
                    break;
                default:
                    if (card.IsValidTarget(null))
                    {
                        d.Add(Verb.PlayCard, s, source);
                    }
                    break;
            }
        }

        IReadOnlyList<PotionModel?> slots = player.PotionSlots;
        bool beltOpen = player.CanUseOrRemovePotions && !rm.IsPotionUseLocked;
        for (int i = 0; i < slots.Count; i++)
        {
            PotionModel? potion = slots[i];
            bool usable = false;
            bool discardable = false;
            if (potion != null && beltOpen && !ctx.IsPotionQueued(potion))
            {
                discardable = true;
                GameRef slot = GameRef.OfPotionSlot(player, i);
                d.Add(Verb.DiscardPotion, s, slot);
                PotionUsage usage = potion.Usage;
                if ((usage == PotionUsage.CombatOnly || usage == PotionUsage.AnyTime) && potion.PassesCustomUsabilityCheck)
                {
                    int before = d.Actions.Count;
                    AddCombatPotionUses(info, d, s, player, potion, slot);
                    usable = d.Actions.Count > before;
                }
            }
            seat.PotionUsable.Add(usable);
            seat.PotionDiscardable.Add(discardable);
        }

        d.Add(Verb.EndTurn, s);
    }

    private static void AddCombatPotionUses(CombatContext info, Decision d, int s, Player player, PotionModel potion, GameRef slot)
    {
        Creature self = player.Creature;
        List<Creature> creatures = info.Creatures;
        int allyCount = info.AllyCount;
        switch (potion.TargetType)
        {
            case TargetType.AnyEnemy:
                for (int c = allyCount; c < creatures.Count; c++)
                {
                    Creature target = creatures[c];
                    if (potion.IsValidTarget(target) && IsHittable(info, c))
                    {
                        d.Add(Verb.UsePotion, s, slot, GameRef.OfCreature(target, c));
                    }
                }
                break;
            case TargetType.AnyPlayer:
                if (potion.CanThrowAtAlly())
                {
                    for (int c = 0; c < allyCount; c++)
                    {
                        Creature target = creatures[c];
                        if (target.IsPlayer && potion.IsValidTarget(target))
                        {
                            d.Add(Verb.UsePotion, s, slot, GameRef.OfCreature(target, c));
                        }
                    }
                }
                else if (potion.IsValidTarget(self))
                {
                    d.Add(Verb.UsePotion, s, slot, GameRef.OfCreature(self, IndexOfCreature(creatures, self)));
                }
                break;
            case TargetType.Self:
                if (potion.IsValidTarget(self))
                {
                    d.Add(Verb.UsePotion, s, slot, GameRef.OfCreature(self, IndexOfCreature(creatures, self)));
                }
                break;
            case TargetType.AnyAlly:
            case TargetType.TargetedNoCreature:
                break;
            default:
                if (potion.IsValidTarget(null))
                {
                    d.Add(Verb.UsePotion, s, slot);
                }
                break;
        }
    }

    private static bool IsHittable(CombatContext info, int index)
    {
        byte v = info.Hittable[index];
        if (v == 0)
        {
            Creature c = info.Creatures[index];
            // Matches SpireHost CombatContext.Hittable encoding (ObsEncoder.Combat.cs:290):
            // 0 = unknown, 1 = hittable, 2 = not hittable.
            v = (byte)(c.IsHittable ? 1 : 2);
            info.Hittable[index] = v;
        }
        return v == 1;
    }

    private static int IndexOfCreature(List<Creature> creatures, Creature c)
    {
        for (int i = 0; i < creatures.Count; i++)
        {
            if (ReferenceEquals(creatures[i], c))
            {
                return i;
            }
        }
        return -1;
    }

    // =========================================================================
    //  2. CARD_SELECT (mirrors SpireHost.Driver.Combat/CardSelection.cs)
    // =========================================================================

    public Decision? BuildCardSelectDecision(RunContext ctx, CombatManager cm, PendingCardSelectPrompt pending)
    {
        bool inCombat = cm.IsInProgress;
        pending.Context.InCombat = inCombat;
        if (inCombat)
        {
            CombatState? state = cm.DebugOnlyGetState();
            PlayerCombatState? pcs = pending.Prompt.Player.PlayerCombatState;
            pending.Context.DuringEnemyTurn = state != null && state.CurrentSide != CombatSide.Player;
            pending.Context.OutsidePlayPhase = pending.Context.DuringEnemyTurn
                || pcs == null
                || pcs.Phase != PlayerTurnPhase.Play;
        }
        else
        {
            pending.Context.DuringEnemyTurn = false;
            pending.Context.OutsidePlayPhase = false;
        }

        int seat = pending.Seat;
        int k = pending.Context.Picked.Count;
        var d = new Decision(
            DecisionKind.CardSelect,
            source: null,
            actingSeat: seat,
            subKind: (int)pending.Context.Kind,
            context: pending.Context)
        {
            Episode = ctx,
            Nested = true,
        };

        if (k < pending.Rules.EffMax)
        {
            int[] taken = pending.Context.OptionPicked;
            for (int i = 0; i < pending.Options.Count; i++)
            {
                int size = pending.Counts != null ? pending.Counts[i] : 1;
                if (taken[i] < size)
                {
                    d.Add(Verb.SelectCard, seat, GameRef.OfCard(pending.Options[i], i));
                }
            }
        }

        if (k == 0)
        {
            if (pending.Rules.ZeroAllowed)
            {
                d.Add(Verb.Skip, seat);
            }
        }
        else if (k >= pending.Rules.EffMin && pending.Rules.NeedConfirm)
        {
            d.Add(Verb.ConfirmSelection, seat);
        }

        if (pending.Rules.Cancelable)
        {
            d.Add(Verb.Cancel, seat);
        }

        if (d.Actions.Count == 0)
        {
            return null;
        }
        d.SealForTest();
        return d;
    }

    // =========================================================================
    //  3. CARD_REWARD (mirrors SpireHost.Driver.Rooms/RemoteRewards.cs & Rewards.cs)
    // =========================================================================

    public Decision? BuildCardRewardDecision(RunContext ctx, PendingCardRewardPrompt pending)
    {
        List<CardCreationResult> options = pending.Reward._cards;
        var exposed = new List<CardRewardAlternative>(pending.Alternatives.Count);
        for (int k = 0; k < pending.Alternatives.Count; k++)
        {
            CardRewardAlternative alt = pending.Alternatives[k];
            if (alt.OptionId == RerollOptionId && !pending.Reward.CanReroll)
            {
                continue;
            }
            exposed.Add(alt);
        }

        int seat = pending.Seat;
        pending.Context.Reward = pending.Reward;
        pending.Context.Options = options;
        pending.Context.Alternatives = exposed;

        var d = new Decision(DecisionKind.CardReward, source: null, actingSeat: seat, context: pending.Context)
        {
            Episode = ctx,
            Nested = true,
        };

        for (int i = 0; i < options.Count; i++)
        {
            d.Add(Verb.PickOfferCard, seat, GameRef.OfCard(options[i].Card, i));
        }
        for (int k = 0; k < exposed.Count; k++)
        {
            d.Add(Verb.ChooseOption, seat, GameRef.OfCardRewardAlt(exposed[k], k));
        }

        if (d.Actions.Count == 0)
        {
            return null;
        }
        d.SealForTest();
        return d;
    }

    // =========================================================================
    //  4. BUNDLE (mirrors SpireHost.Driver.Events/Frames.cs BundleFrame)
    // =========================================================================

    public Decision? BuildBundleDecision(RunContext ctx, PendingBundlePrompt pending)
    {
        int seat = pending.Seat;
        var d = new Decision(DecisionKind.Bundle, source: null, actingSeat: seat, context: pending.Context)
        {
            Episode = ctx,
            Nested = true,
        };
        for (int i = 0; i < pending.Bundles.Count; i++)
        {
            d.Add(Verb.ChooseOption, seat, GameRef.OfBundle(pending.Bundles[i], i));
        }
        if (pending.CanSkip)
        {
            d.Add(Verb.Skip, seat);
        }
        if (d.Actions.Count == 0)
        {
            return null;
        }
        d.SealForTest();
        return d;
    }

    // =========================================================================
    //  5. CRYSTAL (mirrors SpireHost.Driver.Events/Frames.cs CrystalFrame)
    // =========================================================================

    public Decision? BuildCrystalDecision(RunContext ctx, PendingCrystalPrompt pending)
    {
        CrystalSphereMinigame m = pending.Minigame;
        if (m.DivinationCount <= 0)
        {
            return null;
        }
        pending.Context.FillPublicView();
        int seat = pending.Seat;
        var d = new Decision(DecisionKind.Crystal, source: null, actingSeat: seat, context: pending.Context)
        {
            Episode = ctx,
            Nested = true,
        };
        CrystalSphereCell[,] cells = m.cells;
        int w = cells.GetLength(0);
        int h = cells.GetLength(1);
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                CrystalSphereCell c = cells[x, y];
                if (!c.IsHidden)
                {
                    continue;
                }
                GameRef cell = GameRef.OfCrystalCell(c, y * w + x);
                d.Add(Verb.CrystalClick, seat, cell, aux: (int)CrystalSphereMinigame.CrystalSphereToolType.Small);
                d.Add(Verb.CrystalClick, seat, cell, aux: (int)CrystalSphereMinigame.CrystalSphereToolType.Big);
            }
        }
        if (d.Actions.Count == 0)
        {
            return null;
        }
        d.SealForTest();
        return d;
    }

    // =========================================================================
    //  6. REWARD (mirrors SpireHost.Driver.Rooms/RemoteRewards.cs & Rewards.cs)
    // =========================================================================

    public Decision? BuildRewardDecision(
        RunContext ctx,
        RunManager rm,
        RunState run,
        int seat,
        Player player,
        PartnerRewardScreen screen,
        RewardsSetSynchronizer rss)
    {
        RewardsSet set = screen.Set;
        bool completed = rss.IsRewardsSetCompleted(set);
        if (completed && !screen.Terminal)
        {
            return null;
        }

        screen.Context.Set = set;
        screen.Context.Terminal = screen.Terminal;
        var d = new Decision(DecisionKind.Reward, source: null, actingSeat: seat, context: screen.Context)
        {
            Episode = ctx,
        };

        List<Reward> rewards = set.Rewards;
        bool anyUntaken = false;
        for (int i = 0; i < rewards.Count; i++)
        {
            Reward r = rewards[i];
            if (r.SuccessfullySelected)
            {
                continue;
            }
            anyUntaken = true;
            if (r is LinkedRewardSet || r.ParentRewardSet != null)
            {
                continue;
            }
            if (!IsRewardTakeEffective(r, player, run))
            {
                continue;
            }
            if (_state.IsRewardDeclined(seat, r))
            {
                continue;
            }
            d.Add(
                Verb.ChooseOption,
                seat,
                GameRef.OfReward(r, i),
                flags: r is GoldReward ? ActionFlags.AutoGold : ActionFlags.None);
        }

        bool skipDisallowed = set.DisallowSkipping && anyUntaken;
        if (!skipDisallowed && Hook.ShouldProceedToNextMapPoint(run))
        {
            d.Add(Verb.Proceed, seat);
        }

        ExtendOutOfCombatPotions(ctx, rm, run, d, seat);
        if (d.Actions.Count == 0)
        {
            return null;
        }
        d.SealForTest();
        return d;
    }

    public static bool IsRewardTakeEffective(Reward r, Player player, RunState run) => r switch
    {
        PotionReward pr when !player.HasOpenPotionSlots
            && pr.Potion != null
            && Hook.ShouldProcurePotion(run, player.Creature.CombatState, pr.Potion, player) => false,
        CardUpgradeReward => AnyDeckCard(player, upgradable: true),
        CardRemovalReward => AnyDeckCard(player, upgradable: false),
        _ => true,
    };

    public static bool AnyDeckCard(Player player, bool upgradable)
    {
        IReadOnlyList<CardModel> deck = player.Deck.Cards;
        for (int i = 0; i < deck.Count; i++)
        {
            if (upgradable ? deck[i].IsUpgradable : deck[i].IsRemovable)
            {
                return true;
            }
        }
        return false;
    }

    private static readonly Dictionary<Type, bool> s_modifiesGoldCache = new();

    private static bool RelicModifiesGoldGained(RelicModel relic)
    {
        Type t = relic.GetType();
        if (s_modifiesGoldCache.TryGetValue(t, out bool cached))
        {
            return cached;
        }
        System.Reflection.MethodInfo? m1 = t.GetMethod(nameof(AbstractModel.ModifyGoldGained));
        System.Reflection.MethodInfo? m2 = t.GetMethod(nameof(AbstractModel.AfterGoldGained));
        bool modifies = (m1 != null && m1.DeclaringType != typeof(AbstractModel) && m1.DeclaringType != typeof(RelicModel))
            || (m2 != null && m2.DeclaringType != typeof(AbstractModel) && m2.DeclaringType != typeof(RelicModel));
        s_modifiesGoldCache[t] = modifies;
        return modifies;
    }

    /// <summary>
    /// Exact mirror of SpireHost <c>RunDriver.DeferAutoGoldFor</c>: when a gold-modifying relic
    /// (e.g. Bowler Hat) is also offered on the same reward screen, let the policy take the relic first.
    /// </summary>
    public static bool ShouldDeferAutoGold(Decision decision)
    {
        if (decision.Kind != DecisionKind.Reward)
        {
            return false;
        }
        List<LegalAction> actions = decision.Actions;
        for (int i = 0; i < actions.Count; i++)
        {
            GameRef src = actions[i].Source;
            if (src.Kind == RefKind.Reward
                && src.Reward is RelicReward rr
                && rr.Relic != null
                && RelicModifiesGoldGained(rr.Relic))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Exact mirror of SpireHost <c>RunDriver.AutoGold</c>: during training, SpireHost automatically
    /// claims <see cref="GoldReward"/> before querying the neural network, so <see cref="GoldReward"/>
    /// is out-of-distribution for the policy. Returns the lowest-index <see cref="ActionFlags.AutoGold"/>
    /// action when auto-claim applies, or -1 otherwise.
    /// </summary>
    public static int FindAutoGoldActionIndex(Decision decision)
    {
        if (decision.Kind != DecisionKind.Reward || ShouldDeferAutoGold(decision))
        {
            return -1;
        }
        List<LegalAction> actions = decision.Actions;
        for (int i = 0; i < actions.Count; i++)
        {
            if ((actions[i].Flags & ActionFlags.AutoGold) != 0)
            {
                return i;
            }
        }
        return -1;
    }

    // =========================================================================
    //  7. REST (mirrors SpireHost.Driver.Rooms/Rest.cs)
    // =========================================================================

    public Decision? BuildRestDecision(
        RunContext ctx,
        RunManager rm,
        RunState run,
        int seat,
        Player player,
        RestSiteSynchronizer rs)
    {
        IReadOnlyList<RestSiteOption>? opts = rs.GetOptionsForPlayer(player);
        if (opts == null)
        {
            return null;
        }
        int successes = _state.GetRestSuccesses(seat);
        var rc = new RestContext { Options = opts, Successes = successes };
        var d = new Decision(DecisionKind.Rest, source: null, actingSeat: seat, context: rc)
        {
            Episode = ctx,
        };
        for (int i = 0; i < opts.Count; i++)
        {
            RestSiteOption opt = opts[i];
            if (!opt.IsEnabled)
            {
                continue;
            }
            if (opt is MendRestSiteOption)
            {
                for (int t = 0; t < run.Players.Count; t++)
                {
                    if (t != seat)
                    {
                        d.Add(Verb.ChooseOption, seat, GameRef.OfRestOption(opt, i), aux: t);
                    }
                }
                continue;
            }
            d.Add(Verb.ChooseOption, seat, GameRef.OfRestOption(opt, i));
        }
        if (successes > 0 || opts.Count == 0)
        {
            d.Add(Verb.Proceed, seat);
        }
        if (d.Actions.Count == 0)
        {
            return null;
        }
        ExtendOutOfCombatPotions(ctx, rm, run, d, seat);
        d.SealForTest();
        return d;
    }

    // =========================================================================
    //  8. SHOP (mirrors SpireHost.Driver.Rooms/Shop.cs)
    // =========================================================================

    public Decision? BuildShopDecision(
        RunContext ctx,
        RunManager rm,
        RunState run,
        int seat,
        Player player,
        MerchantSynchronizer ms)
    {
        // Wait if LordsParasol is currently purchasing everything for this seat.
        IReadOnlyList<RelicModel> relics = player.Relics;
        for (int i = 0; i < relics.Count; i++)
        {
            if (relics[i] is LordsParasol parasol && parasol.LastPurchaseEverythingTask is { IsCompleted: false })
            {
                return null;
            }
        }

        MerchantInventory? inv = ms.GetInventoryFor(player);
        if (inv == null || inv._purchaseInFlight)
        {
            return null;
        }
        var sc = new ShopContext { Inventory = inv, FakeMerchant = false };
        var d = new Decision(DecisionKind.Shop, source: null, actingSeat: seat, context: sc)
        {
            Episode = ctx,
        };
        List<MerchantEntry> entries = inv.AllEntries;
        for (int i = 0; i < entries.Count; i++)
        {
            MerchantEntry e = entries[i];
            if (IsShopEntryPurchasable(e, player, run))
            {
                d.Add(Verb.ChooseOption, seat, GameRef.OfShopEntry(e, i));
            }
        }
        d.Add(Verb.Proceed, seat);
        ExtendOutOfCombatPotions(ctx, rm, run, d, seat);
        d.SealForTest();
        return d;
    }

    public static bool IsShopEntryPurchasable(MerchantEntry e, Player player, RunState run)
    {
        if (!e.IsStocked || !e.EnoughGold)
        {
            return false;
        }
        return e switch
        {
            MerchantPotionEntry pe => pe.Model != null
                && player.HasOpenPotionSlots
                && Hook.ShouldProcurePotion(run, player.Creature.CombatState, pe.Model, player),
            MerchantCardRemovalEntry => AnyDeckCard(player, upgradable: false),
            _ => true,
        };
    }

    // =========================================================================
    //  9. EVENT (mirrors SpireHost.Driver.Events/EventRoomHandler.cs)
    // =========================================================================

    public Decision? BuildEventDecision(
        RunContext ctx,
        RunManager rm,
        RunState run,
        int seat,
        Player player,
        EventSynchronizer es)
    {
        EventModel ev;
        try
        {
            ev = es.GetEventForPlayer(player);
        }
        catch
        {
            return null;
        }

        bool multi = run.Players.Count > 1;
        var ec = new EventContext();
        ec.BeginPage(ev);
        ec.SeatVotes.Clear();

        var d = new Decision(DecisionKind.Event, source: null, actingSeat: seat, context: ec)
        {
            Episode = ctx,
        };

        if (ev.IsFinished)
        {
            ec.AddSynthesizedProceed();
            d.Add(Verb.Proceed, seat);
            ExtendOutOfCombatPotions(ctx, rm, run, d, seat);
            d.SealForTest();
            return d;
        }

        bool sharedVote = multi && ev.IsShared;
        if (sharedVote && es.GetPlayerVote(player).HasValue)
        {
            return null;
        }

        IReadOnlyList<EventOption> opts = ev.CurrentOptions;
        for (int i = 0; i < opts.Count; i++)
        {
            EventOption opt = opts[i];
            bool willKill = opt.WillKillPlayer?.Invoke(player) ?? false;
            EventOptionInfo info = ec.AddOption(opt, i, willKillPlayer: willKill);
            if (opt.IsLocked)
            {
                continue;
            }
            if (opt.WasChosen && opt.DisableOnChosen)
            {
                continue;
            }
            if (multi && willKill)
            {
                continue;
            }
            info.Legal = true;
            d.Add(Verb.ChooseOption, seat, GameRef.OfEventOption(opt, i));
        }

        if (d.Actions.Count == 0)
        {
            return null;
        }

        if (sharedVote)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                uint? vote = es.GetPlayerVote(run.Players[s]);
                ec.SeatVotes.Add(vote.HasValue ? (int)vote.Value : -1);
            }
        }

        ExtendOutOfCombatPotions(ctx, rm, run, d, seat);
        d.SealForTest();
        return d;
    }

    // =========================================================================
    //  10. TREASURE (mirrors SpireHost.Driver.Rooms/Treasure.cs)
    // =========================================================================

    public Decision? BuildTreasureDecision(
        RunContext ctx,
        RunManager rm,
        RunState run,
        int seat,
        Player player,
        TreasureRoom room,
        TreasureRoomRelicSynchronizer ts)
    {
        bool multi = run.Players.Count > 1;
        var tc = new TreasureContext
        {
            Room = room,
            Finished = _state.IsTreasureAwardFinished(),
            Empty = _state.IsTreasureEmpty(),
            Awarded = _state.GetTreasureAwarded(),
        };
        tc.SeatVotes.Clear();

        if (!_state.HasOpenedTreasureChest(seat))
        {
            tc.Relics = Array.Empty<RelicModel>();
            tc.GoldGained = 0;
            var chest = new Decision(
                DecisionKind.Treasure,
                source: null,
                actingSeat: seat,
                subKind: (int)TreasurePhase.Chest,
                context: tc)
            {
                Episode = ctx,
            };
            chest.Add(Verb.OpenChest, seat);
            ExtendOutOfCombatPotions(ctx, rm, run, chest, seat);
            chest.SealForTest();
            return chest;
        }

        tc.GoldGained = _state.GetTreasureGold(seat);
        var d = new Decision(
            DecisionKind.Treasure,
            source: null,
            actingSeat: seat,
            subKind: (int)TreasurePhase.Relic,
            context: tc)
        {
            Episode = ctx,
        };

        if (tc.Finished)
        {
            tc.Relics = Array.Empty<RelicModel>();
            d.Add(Verb.Proceed, seat);
            ExtendOutOfCombatPotions(ctx, rm, run, d, seat);
            d.SealForTest();
            return d;
        }

        if (_state.HasVotedTreasure(seat, out _) || ts.GetPlayerVote(player)?.voteReceived == true)
        {
            return null;
        }

        IReadOnlyList<RelicModel>? relics = ts.CurrentRelics;
        if (relics == null || relics.Count == 0)
        {
            return null;
        }

        tc.Relics = relics;
        for (int i = 0; i < relics.Count; i++)
        {
            d.Add(Verb.ChooseOption, seat, GameRef.OfTreasureRelic(relics[i], i));
        }

        if (multi)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                if (_state.HasVotedTreasure(s, out int localVote))
                {
                    tc.SeatVotes.Add(localVote);
                }
                else
                {
                    var pv = ts.GetPlayerVote(run.Players[s]);
                    tc.SeatVotes.Add(pv is { voteReceived: true, index: int idx } ? idx : -1);
                }
            }
        }
        else
        {
            d.Add(Verb.Skip, seat);
        }

        ExtendOutOfCombatPotions(ctx, rm, run, d, seat);
        d.SealForTest();
        return d;
    }

    // =========================================================================
    //  11. MAP (mirrors SpireHost.Driver/MapHandler.cs)
    // =========================================================================

    public Decision? BuildMapDecision(RunContext ctx, RunManager rm, RunState run, int seat, Player player)
    {
        MapSelectionSynchronizer mapSync = rm.MapSelectionSynchronizer;
        if (mapSync.GetVote(player) is MapVote existing && existing.mapGenerationCount == mapSync.MapGenerationCount)
        {
            return null;
        }
        if (!Hook.ShouldProceedToNextMapPoint(run))
        {
            return null;
        }
        ActMap? map = run.Map;
        if (map == null)
        {
            return null;
        }

        var mc = new MapContext { Map = map };
        List<MapPoint> travelable = mc.Travelable;
        IReadOnlyList<MapCoord> visited = run.VisitedMapCoords;
        if (visited.Count == 0)
        {
            if (map.StartingMapPoint != null)
            {
                travelable.Add(map.StartingMapPoint);
            }
        }
        else
        {
            MapCoord last = visited[visited.Count - 1];
            if (map.SecondBossMapPoint != null && last == map.BossMapPoint.coord)
            {
                travelable.Add(map.SecondBossMapPoint);
            }
            else if (last.row == map.GetRowCount() - 1)
            {
                travelable.Add(map.BossMapPoint);
            }
            else
            {
                MapPoint? point = map.GetPoint(last);
                if (point == null)
                {
                    if (map.StartingMapPoint != null)
                    {
                        travelable.Add(map.StartingMapPoint);
                    }
                }
                else
                {
                    foreach (MapPoint next in MapTravel.GetTravelablePointsFrom(run, point))
                    {
                        travelable.Add(next);
                    }
                }
            }
        }
        if (travelable.Count == 0)
        {
            return null;
        }
        travelable.Sort(static (a, b) => a.coord.row != b.coord.row
            ? a.coord.row.CompareTo(b.coord.row)
            : a.coord.col.CompareTo(b.coord.col));

        if (run.Players.Count > 1)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                MapPoint? votedPt = null;
                if (mapSync.GetVote(run.Players[s]) is MapVote mv && mv.mapGenerationCount == mapSync.MapGenerationCount)
                {
                    votedPt = map.GetPoint(mv.coord);
                }
                mc.SeatVotes.Add(votedPt);
            }
        }

        var d = new Decision(DecisionKind.Map, source: null, actingSeat: seat, context: mc)
        {
            Episode = ctx,
        };
        for (int i = 0; i < travelable.Count; i++)
        {
            d.Add(Verb.Travel, seat, GameRef.OfMapPoint(travelable[i]));
        }

        ExtendOutOfCombatPotions(ctx, rm, run, d, seat);
        d.SealForTest();
        return d;
    }

    // =========================================================================
    //  OUT-OF-COMBAT POTIONS (mirrors SpireHost.Driver.Rooms/Potions.cs)
    // =========================================================================

    public void ExtendOutOfCombatPotions(RunContext ctx, RunManager rm, RunState run, Decision decision, int seat)
    {
        if (decision.Nested || CombatManager.Instance.IsInProgress || run.IsGameOver || rm.IsPotionUseLocked)
        {
            return;
        }
        Player player = run.Players[seat];
        if (player.Creature.IsDead || !player.CanUseOrRemovePotions)
        {
            return;
        }
        IReadOnlyList<PotionModel?> slots = player.PotionSlots;
        for (int i = 0; i < slots.Count; i++)
        {
            PotionModel? p = slots[i];
            if (p == null || ctx.IsPotionQueued(p) || p.HasBeenRemovedFromState || _state.IsPotionPendingDiscard(p))
            {
                continue;
            }
            decision.Add(Verb.DiscardPotion, seat, GameRef.OfPotionSlot(player, i), payload: p);
            if (TryUiUseOutOfCombat(p, player, out Creature? target))
            {
                decision.Add(Verb.UsePotion, seat, GameRef.OfPotionSlot(player, i), payload: target);
            }
        }
    }

    public static bool TryUiUseOutOfCombat(PotionModel p, Player owner, out Creature? target)
    {
        target = null;
        if (p.Usage != PotionUsage.AnyTime || !p.PassesCustomUsabilityCheck)
        {
            return false;
        }
        TargetType tt = p.TargetType;
        Creature self = owner.Creature;
        if (tt == TargetType.AnyEnemy || p.CanThrowAtAlly())
        {
            return false;
        }
        Creature? uiTarget = tt == TargetType.Self ? self : null;
        Creature? enqueued = uiTarget ?? (p.IsValidTarget(self) ? self : null);
        Creature? atExecution = enqueued != null
            ? enqueued.Player!.Creature
            : (tt != TargetType.TargetedNoCreature ? self : null);
        if (!p.IsValidTarget(atExecution))
        {
            return false;
        }
        target = uiTarget;
        return true;
    }

    // =========================================================================
    //  COMM_MODE FAIR-PLAY TEAMMATE COLLECTION
    // =========================================================================

    public List<TeammateCommEntry> CollectTeammateComm(int actingSeat, bool commMode)
    {
        if (!commMode)
        {
            return new List<TeammateCommEntry>();
        }
        RunState? run = RunManager.Instance.DebugOnlyGetState();
        if (run == null || run.Players.Count <= 1 || CombatManager.Instance.IsInProgress)
        {
            return new List<TeammateCommEntry>();
        }

        var raw = new List<TeammateCommEntry>(run.Players.Count - 1);
        AbstractRoom? room = run.CurrentRoom;

        for (int s = 0; s < run.Players.Count; s++)
        {
            if (s == actingSeat)
            {
                continue;
            }
            Player ally = run.Players[s];

            // 1. Opened CardReward ONLY (fair-play gate: never leak unopened _cards).
            if (_state.TryGetOpenedCardReward(ally.NetId, out CardReward? openedCr) && openedCr != null)
            {
                var entry = new TeammateCommEntry
                {
                    Seat = s,
                    Screen = "card_reward",
                    CardRewardOpened = true,
                };
                foreach (CardModel c in openedCr.Cards)
                {
                    entry.Options.Add(new PrivateOptionEntry
                    {
                        Kind = "card_reward",
                        Id = c.Id.Entry,
                        Upgraded = c.CurrentUpgradeLevel,
                        Enabled = true,
                    });
                }
                raw.Add(entry);
                continue;
            }

            // 2. Teammate shop shelf
            if (room is MerchantRoom && RunManager.Instance.MerchantSynchronizer is { } ms)
            {
                MerchantInventory? inv = ms.GetInventoryFor(ally);
                if (inv != null)
                {
                    var entry = new TeammateCommEntry { Seat = s, Screen = "shop" };
                    foreach (MerchantEntry me in inv.AllEntries)
                    {
                        if (!me.IsStocked) continue;
                        entry.Options.Add(DescribeShopEntry(me));
                    }
                    raw.Add(entry);
                    continue;
                }
            }

            // 3. Teammate rest options
            if (room is RestSiteRoom && RunManager.Instance.RestSiteSynchronizer is { } rs)
            {
                IReadOnlyList<RestSiteOption>? opts = rs.GetOptionsForPlayer(ally);
                if (opts != null && opts.Count > 0)
                {
                    var entry = new TeammateCommEntry { Seat = s, Screen = "rest" };
                    foreach (RestSiteOption opt in opts)
                    {
                        entry.Options.Add(new PrivateOptionEntry
                        {
                            Kind = "rest_option",
                            Id = opt.OptionId,
                            Enabled = opt.IsEnabled,
                        });
                    }
                    raw.Add(entry);
                    continue;
                }
            }

            // 4. Teammate non-shared event options
            if (room is EventRoom && RunManager.Instance.EventSynchronizer is { } es)
            {
                try
                {
                    EventModel ev = es.GetEventForPlayer(ally);
                    if (!ev.IsShared && !ev.IsFinished)
                    {
                        var entry = new TeammateCommEntry { Seat = s, Screen = "event" };
                        foreach (EventOption eo in ev.CurrentOptions)
                        {
                            entry.Options.Add(new PrivateOptionEntry
                            {
                                Kind = "event_option",
                                Id = eo.TextKey ?? "",
                                Enabled = !eo.IsLocked,
                            });
                        }
                        raw.Add(entry);
                    }
                }
                catch
                {
                }
            }
        }

        return SeatPerspectiveFilter.FilterTeammateComm(actingSeat, commMode, raw);
    }

    public static T RunWithSeatContext<T>(Player seatPlayer, Func<T> encode)
    {
        ulong? saved = LocalContext.NetId;
        try
        {
            LocalContext.NetId = seatPlayer.NetId;
            return encode();
        }
        finally
        {
            LocalContext.NetId = saved;
        }
    }

    private static PrivateOptionEntry DescribeShopEntry(MerchantEntry e) => e switch
    {
        MerchantCardEntry ce when ce.CreationResult != null => new PrivateOptionEntry
        {
            Kind = "shop_card",
            Id = ce.CreationResult.Card.Id.Entry,
            Upgraded = ce.CreationResult.Card.CurrentUpgradeLevel,
            Price = e.Cost,
            OnSale = ce.IsOnSale,
            Stocked = e.IsStocked,
            Enabled = e.EnoughGold,
        },
        MerchantRelicEntry re when re.Model != null => new PrivateOptionEntry
        {
            Kind = "shop_relic",
            Id = re.Model.Id.Entry,
            Price = e.Cost,
            Stocked = e.IsStocked,
            Enabled = e.EnoughGold,
        },
        MerchantPotionEntry pe when pe.Model != null => new PrivateOptionEntry
        {
            Kind = "shop_potion",
            Id = pe.Model.Id.Entry,
            Price = e.Cost,
            Stocked = e.IsStocked,
            Enabled = e.EnoughGold,
        },
        MerchantCardRemovalEntry => new PrivateOptionEntry
        {
            Kind = "shop_removal",
            Id = "CARD_REMOVAL",
            Price = e.Cost,
            Stocked = e.IsStocked,
            Enabled = e.EnoughGold,
        },
        _ => new PrivateOptionEntry
        {
            Kind = "shop_other",
            Id = e.GetType().Name,
            Price = e.Cost,
            Stocked = e.IsStocked,
            Enabled = e.EnoughGold,
        },
    };
}
