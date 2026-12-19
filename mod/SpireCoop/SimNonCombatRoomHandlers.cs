// SimNonCombatRoomHandlers.cs -- non-combat screen helpers for advisor mode: room nodes, wire shapes of shop / event / relic options, fake-merchant buys.
// Originally ported from zhiyue/sts2-rl-agent (STS2BridgeMod); rewritten clean-room.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.AutoSlay;
using MegaCrit.Sts2.Core.AutoSlay.Handlers;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Relics;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SpireMentor;

/// <summary>
/// Scene-tree locations and small UI predicates shared by the advisor's
/// screen readers (SimScreenAdvice) and this file's helpers.
/// </summary>
internal static class SimRoomNodes
{
    internal const string RoomContainer = "/root/Game/RootSceneContainer/Run/RoomContainer";
    internal const string RestSiteRoomPath = RoomContainer + "/RestSiteRoom";
    internal const string EventRoomPath = RoomContainer + "/EventRoom";
    internal const string TreasureRoomPath = RoomContainer + "/TreasureRoom";

    /// <summary>
    /// The live shop room, found by type through the run's room container
    /// (`NMerchantRoom.Instance` = `NRun.MerchantRoom`, in every supported
    /// build). Never by node path: v0.113.0 made `NMerchantRoom` abstract and
    /// instantiates `rooms/standard_merchant_room` or
    /// `rooms/blitz_merchant_room` instead, so `RoomContainer/MerchantRoom`
    /// stopped existing and both lanes stood in front of a shop they could
    /// not see (live, 2026-11-13). The game's own AutoSlay moved the same way
    /// (v0.113.0 `ShopRoomHandler`).
    /// </summary>
    internal static NMerchantRoom? MerchantRoom()
    {
        NMerchantRoom? room = NMerchantRoom.Instance;
        return room != null && GodotObject.IsInstanceValid(room) ? room : null;
    }

}

/// <summary>
/// Wire vocabulary of the non-combat decision messages (PROTOCOL.md section 3/4).
/// Names and values are fixed: handlers, the advisor and the Python drivers all
/// key off these strings.
/// </summary>
internal static class NonCombatBridgeProtocol
{
    // Message fields
    public const string TypeField = "type";

    // Message types
    public const string CardSelectState = "card_select";
    public const string CardRewardState = "card_reward";
    public const string RestSiteState = "rest_site";
    public const string RewardScreenState = "reward_screen";
    public const string CardBundleState = "card_bundle";
    public const string CrystalSphereState = "crystal_sphere";
    public const string ShopState = "shop";
    public const string EventState = "event";
    public const string TreasureState = "treasure";
    public const string BossRelicState = "boss_relic";

    // Descriptive per-option actions
    public const string RestOptionAction = "rest_option";
    public const string LeaveShopAction = "leave_shop";
    public const string BuyCardAction = "buy_card";
    public const string BuyRelicAction = "buy_relic";
    public const string BuyPotionAction = "buy_potion";
    public const string RemoveCardAction = "remove_card";
    public const string BuyItemAction = "buy_item";
    /// <summary>One of the Blitz merchant's free wares (v0.113.0+, SimBlitzShop).</summary>
    public const string BlitzChoiceAction = "blitz_choice";
    public const string EventChoiceAction = "event_choice";
    public const string CollectTreasureAction = "collect";
    public const string PickRelicAction = "pick_relic";
    // The reward screen: the engine plays it on a `reward_screen` run
    // (GH #1620); the advisor's runs auto-collect.
    public const string PotionSwapAction = "potion_swap";
    // No action for the potion popup (drink out of combat, discard; GH #1606):
    // the advisor's runs never offer it, so the mod leaves those to the player.
    public const string PickCardBundleAction = "pick_card_bundle";
    public const string DivineCellAction = "divine_cell";
    public const string ProceedAction = "proceed";

}


/// <summary>
/// The wire shape of one offered relic. Shared by the boss/Ancient screen,
/// the treasure chest and advisor mode, so a relic looks the same to the
/// policy whichever lane is asking (the option sets must not diverge --
/// see SimMapHandler.AvailableNodes for the same rule on map nodes).
/// </summary>
internal static class SimRelicOptions
{
    internal static Dictionary<string, object> Option(int index, string action, RelicModel relic) => new()
    {
        ["index"] = index,
        ["id"] = relic.Id.Entry,
        ["action"] = action,
        ["label"] = relic.Title.GetFormattedText(),
        ["description"] = relic.DynamicDescription.GetFormattedText(),
        ["enabled"] = true,
        ["relic"] = SimStateExtractor.SerializeRelic(relic),
    };
}


/// <summary>
/// A rest-site option's slot in <c>NRestSiteRoom.Options</c> (the player's
/// <c>RestSiteSynchronizer</c> list: <c>RestSiteOption.Generate</c> order,
/// minus options already taken). A disabled option keeps its slot, so this is
/// the index the sim engine's <c>rest_option</c> action uses -- unlike the
/// message <c>index</c>, which is renumbered over the enabled options only.
/// </summary>
internal static class SimRestOptionSlot
{
    // `object`, not RestSiteOption, so this file needs no extra game-namespace
    // import (release content-marker budget). Equals is the option's own
    // override (OptionId + Owner), the same test `room.Options.Contains` uses.
    internal static int Of(NRestSiteRoom room, object option)
    {
        int i = 0;
        foreach (var o in room.Options)
        {
            if (Equals(o, option))
            {
                return i;
            }
            i++;
        }
        return -1;
    }
}

internal static class SimShopRoomHandler
{

    internal static Dictionary<string, object> ShopOption(NMerchantSlot slot, int index)
    {
        string action = ShopAction(slot);
        var option = new Dictionary<string, object>
        {
            ["index"] = index,
            ["id"] = action,
            ["action"] = action,
            ["label"] = ShopEntryId(slot),
            ["description"] = $"Cost: {slot.Entry.Cost}",
            ["enabled"] = slot.Entry.IsStocked && slot.Entry.EnoughGold,
            ["price"] = slot.Entry.Cost,
        };
        // The merchant's one discounted card (MerchantCardEntry.IsOnSale);
        // `price` is already the sale price.
        if (slot.Entry is MerchantCardEntry saleCard)
        {
            option["on_sale"] = saleCard.IsOnSale;
        }
        Dictionary<string, object?>? detail = ShopEntryDetail(slot);
        if (detail != null)
        {
            option["item"] = detail;
        }
        return option;
    }

    /// <summary>
    /// Display row for one merchant slot, stocked or not, affordable or not.
    /// The workbench mirror renders the whole shopfront from these; the
    /// advice ``options`` stay purchasable-only (see ShopOption callers).
    /// </summary>
    internal static Dictionary<string, object> ShopStockRow(NMerchantSlot slot)
    {
        var row = new Dictionary<string, object>
        {
            ["kind"] = ShopAction(slot),
            ["label"] = ShopEntryId(slot),
            ["price"] = slot.Entry.Cost,
            ["stocked"] = slot.Entry.IsStocked,
            ["affordable"] = slot.Entry.EnoughGold,
        };
        if (slot.Entry is MerchantCardEntry saleCard)
            row["on_sale"] = saleCard.IsOnSale;
        Dictionary<string, object?>? detail = ShopEntryDetail(slot);
        if (detail != null)
            row["item"] = detail;
        return row;
    }

    private static Dictionary<string, object?>? ShopEntryDetail(NMerchantSlot slot)
    {
        try
        {
            return slot.Entry switch
            {
                MerchantCardEntry cardEntry when cardEntry.CreationResult?.Card != null =>
                    SimStateExtractor.SerializeCard(cardEntry.CreationResult.Card),
                MerchantRelicEntry relicEntry when relicEntry.Model != null =>
                    SimStateExtractor.SerializeRelic(relicEntry.Model),
                MerchantPotionEntry potionEntry when potionEntry.Model != null =>
                    SimStateExtractor.SerializePotionSlot(potionEntry.Model, -1),
                _ => SimBlitzShop.Detail(slot.Entry),
            };
        }
        catch (Exception ex)
        {
            AutoSlayLog.Warn($"[SimShop] Error building shop entry detail: {ex.Message}");
            return null;
        }
    }

    internal static int? SafePurgeCost(List<NMerchantSlot> purchasableSlots)
    {
        try
        {
            NMerchantCardRemoval? removal = purchasableSlots.OfType<NMerchantCardRemoval>().FirstOrDefault();
            return removal?.Entry.Cost;
        }
        catch
        {
            return null;
        }
    }

    /// <summary>Descriptive wire action, keyed by the slot NODE type.</summary>
    private static string ShopAction(NMerchantSlot slot) => slot switch
    {
        NMerchantCard => NonCombatBridgeProtocol.BuyCardAction,
        NMerchantRelic => NonCombatBridgeProtocol.BuyRelicAction,
        NMerchantPotion => NonCombatBridgeProtocol.BuyPotionAction,
        NMerchantCardRemoval => NonCombatBridgeProtocol.RemoveCardAction,
        _ when SimBlitzShop.IsBlitzEntry(slot.Entry) => NonCombatBridgeProtocol.BlitzChoiceAction,
        _ => NonCombatBridgeProtocol.BuyItemAction,
    };

    /// <summary>Human/wire label of what a slot sells, keyed by the ENTRY type.</summary>
    internal static string ShopEntryId(NMerchantSlot slot) => slot.Entry switch
    {
        MerchantCardEntry card => card.CreationResult?.Card?.Id.Entry ?? "card",
        MerchantRelicEntry relic => relic.Model?.Id.Entry ?? "relic",
        MerchantPotionEntry potion => potion.Model?.Id.Entry ?? "potion",
        MerchantCardRemovalEntry => NonCombatBridgeProtocol.RemoveCardAction,
        _ when SimBlitzShop.Kind(slot.Entry) is { } kind => "blitz:" + kind,
        _ => slot.Entry?.GetType().Name ?? "unknown",
    };

}

internal static class SimEventRoomHandler
{
    private static readonly TimeSpan FakeMerchantProceedWait = TimeSpan.FromSeconds(10);
    private const int FakeMerchantSettleMs = 300;

    internal const string FakeMerchantEventId = "FAKE_MERCHANT";

    /// <summary>
    /// The relics that can be bought right now, in shopfront order (the
    /// event's shuffle order). Empty once the fight has started (the merchant
    /// button is hidden and the shopfront cannot open).
    /// </summary>
    internal static List<NMerchantSlot> FakeMerchantPurchasable(NFakeMerchant merchant)
    {
        if (merchant.MerchantButton is not { } button || !button.IsVisibleInTree())
        {
            return new List<NMerchantSlot>();
        }
        return merchant.Inventory.GetAllSlots()
            .Where(s => s is NMerchantRelic && s.Entry is { IsStocked: true, EnoughGold: true })
            .ToList();
    }

    /// <summary>Option 0 leaves; option i (1..n) buys <paramref name="slots"/>[i-1].</summary>
    internal static List<Dictionary<string, object>> FakeMerchantShopOptions(List<NMerchantSlot> slots)
    {
        var options = new List<Dictionary<string, object>>
        {
            new()
            {
                ["index"] = 0,
                ["id"] = NonCombatBridgeProtocol.LeaveShopAction,
                ["action"] = NonCombatBridgeProtocol.LeaveShopAction,
                ["label"] = "Leave",
                ["enabled"] = true,
            },
        };
        options.AddRange(slots.Select((slot, i) => SimShopRoomHandler.ShopOption(slot, i + 1)));
        return options;
    }

    /// <summary>
    /// Every relic slot, sold or not, each buyable one naming the option that
    /// buys it (the regular shop's <c>stock</c> shape).
    /// </summary>
    internal static List<Dictionary<string, object>> FakeMerchantStock(NFakeMerchant merchant, List<NMerchantSlot> slots) =>
        merchant.Inventory.GetAllSlots()
            .Where(s => s is NMerchantRelic)
            .Select(slot =>
            {
                Dictionary<string, object> row = SimShopRoomHandler.ShopStockRow(slot);
                int at = slots.IndexOf(slot);
                if (at >= 0)
                {
                    row["option"] = at + 1;
                }
                return row;
            })
            .ToList();

    /// <summary>
    /// Open the shopfront the way a player does, buy, and close it again so
    /// the next decision (another buy, the throw, or leaving) starts from the
    /// same screen. `MerchantOpened` is the signal the button publishes; the
    /// node's handler does the Proceed bookkeeping a direct `Inventory.Open()`
    /// would skip (NFakeMerchant.cs:333).
    /// </summary>
    internal static async Task BuyFromFakeMerchantAsync(NFakeMerchant merchant, NMerchantSlot slot, CancellationToken ct)
    {
        NMerchantInventory inventory = merchant.Inventory;
        merchant.MerchantButton.EmitSignal(NMerchantButton.SignalName.MerchantOpened, merchant.MerchantButton);
        await WaitHelper.Until(() => inventory.IsOpen, ct, FakeMerchantProceedWait,
            "FakeMerchant shopfront did not open");

        Task purchase = SimGameApi.Purchase(slot.Entry, inventory.Inventory);
        await purchase;
        await Task.Delay(FakeMerchantSettleMs, ct);

        NBackButton? back = UiHelper.FindFirst<NBackButton>(merchant);
        if (back != null && back.IsVisibleInTree())
        {
            await UiHelper.Click(back);
        }
        await WaitHelper.Until(() => !inventory.IsOpen, ct, FakeMerchantProceedWait,
            "FakeMerchant shopfront did not close");
    }

    /// <summary>
    /// The game's own <c>EventOption.WillKillPlayer</c> verdict for one option,
    /// or <c>null</c> when the predicate threw.
    /// </summary>
    /// <remarks>
    /// Deliberately tri-state rather than a plain <c>bool</c>. A missing predicate
    /// or a missing Owner really is "not flagged" — <c>EventRoomHandler.cs:97</c>
    /// keeps exactly those options — so <c>false</c> is faithful there. A probe that
    /// THREW is different: emitting <c>false</c> would tell the Python guard that the
    /// world said SAFE, when in fact nothing was computed. <c>null</c> makes it fall
    /// back to its HP-cost parse instead. Same contract as the headless arm's probe
    /// in <c>RunSimulator</c>, so both bridges speak one dialect.
    /// </remarks>
    private static bool? SafeWillKillPlayer(NEventOptionButton option)
    {
        var predicate = option.Option.WillKillPlayer;
        var owner = option.Event.Owner;
        if (predicate == null || owner == null) return false;
        try { return predicate(owner); }
        catch (Exception ex)
        {
            AutoSlayLog.Warn(
                $"WillKillPlayer probe ({option.Option.TextKey}) failed, reporting unknown: "
                + $"{ex.GetType().Name}: {ex.Message}");
            return null;
        }
    }

    /// <summary>
    /// The event options as sent on the wire. <c>text_key</c> is the option's
    /// loc-key prefix; its tail is the enum id the run policy was trained on
    /// (e.g. Neow's options). <c>relic_id</c> marks relic-granting options.
    /// <c>will_kill_player</c> is the game's own lethality verdict, where
    /// null means "could not be computed", never "safe". <c>is_proceed</c>
    /// marks the button that leaves a finished event.
    /// </summary>
    internal static List<Dictionary<string, object?>> EventOptions(List<NEventOptionButton> options) =>
        options.Select((button, i) => new Dictionary<string, object?>
        {
            ["index"] = i,
            ["id"] = NonCombatBridgeProtocol.EventChoiceAction,
            ["action"] = NonCombatBridgeProtocol.EventChoiceAction,
            ["label"] = button.Option.Title.GetFormattedText(),
            ["description"] = button.Option.Description.GetFormattedText(),
            ["enabled"] = !button.Option.IsLocked,
            ["event_id"] = button.Event.Id.Entry,
            ["text_key"] = button.Option.TextKey ?? "",
            ["relic_id"] = button.Option.Relic?.Id.Entry ?? "",
            ["will_kill_player"] = SafeWillKillPlayer(button),
            // The event is over and this button leaves the room
            // (EventOption.IsProceed). The headless host walks to the map by
            // itself at that point, so a client mirroring it clicks these.
            ["is_proceed"] = button.Option.IsProceed,
        }).ToList();
}

/// <summary>
/// Whether the player can take a potion right now. A full belt is not the
/// only refusal: PotionCmd.TryToProcure first asks every hook listener's
/// ShouldProcurePotion (v0.107.1), and the Sozu relic says no for its owner.
/// Offering such a potion makes the click fail silently -- the shop keeps the
/// item and the gold, the reward keeps its button -- so the same choice comes
/// round again until the loop guard stops autoplay.
/// </summary>
internal static class SimPotionRules
{
    /// <summary>
    /// True when <paramref name="me"/> would get <paramref name="potion"/>:
    /// a free belt slot and no hook refusing it. A null potion is judged on
    /// the belt alone.
    /// </summary>
    public static bool CanProcure(Player me, PotionModel? potion)
    {
        if (!me.HasOpenPotionSlots)
            return false;
        return potion == null
            || Hook.ShouldProcurePotion(me.RunState, me.Creature.CombatState, potion, me);
    }

    /// <summary>
    /// True when the belt is the ONLY thing refusing <paramref name="potion"/>:
    /// no free slot, but every hook would let it in. Discarding a held potion
    /// then makes it claimable, which the reward screen offers as a swap
    /// (GH #1069). A hook refusal (Sozu) is no swap: no discard helps.
    /// </summary>
    public static bool BlockedOnlyByFullBelt(Player me, PotionModel? potion)
    {
        return potion != null
            && !me.HasOpenPotionSlots
            && Hook.ShouldProcurePotion(me.RunState, me.Creature.CombatState, potion, me);
    }
}
