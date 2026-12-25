// SimScreenAdvice.cs -- describe (and drive) the non-combat decision screen
// a HUMAN is looking at, for advisor mode.
// Originally ported from zhiyue/sts2-rl-agent (STS2BridgeMod); rewritten clean-room.
//
// In advisor mode the real screen is up and the player is staring at it, so
// advice has to be built FROM the live screen nodes, and "AI takes this
// decision" has to click them.
//
// Screen -> click recipes are the ones the game's own AutoSlay handlers use
// (v0.107.1 decomp):
//   NCardRewardSelectionScreen: UiHelper.FindAll<NCardHolder> +
//     holder.EmitSignal(NCardHolder.SignalName.Pressed, holder)
//     (verified in live sweeps)
//   NCardGridSelectionScreen and subclasses (simple select, deck upgrade /
//     transform / enchant, choose-a-card): UiHelper.FindFirst<NCardGrid> +
//     grid.EmitSignal(NCardGrid.SignalName.HolderPressed, holder), then
//     %Confirm if the screen requires manual confirmation
//     (SimpleCardSelectScreenHandler.cs:36-70).

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading;
using Godot;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Relics;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SpireMentor;

/// <summary>
/// A decision the player is being asked to make on a screen: what to send the
/// advisor, and how to execute the answer.
/// </summary>
internal sealed class SimScreenDecision
{
    /// <summary>Wire `advice_for` value ("card_reward" / "card_select").</summary>
    public string AdviceFor = "";

    /// <summary>The advice_request payload (minus type/advice_for).</summary>
    public Dictionary<string, object> State = new();

    /// <summary>Number of offered options, for validating a recommendation.</summary>
    public int OptionCount;

    /// <summary>
    /// The advisor-visible label of each option, in the SAME order the
    /// options were sent, spelled exactly as the Python builder spells it
    /// (card `Title` for the card screens, `type@(col,row)` for the map).
    ///
    /// This is the takeover's cross-check: an index alone is only as good as
    /// the assumption that the option list has not been re-ordered between
    /// describe and click, and on the reward screen that assumption is
    /// genuinely unsafe -- `SetOptions` QueueFrees the previous holders and
    /// adds the new ones in the same call (NCardRewardSelectionScreen.cs:302-
    /// 316), so a read landing in that window sees BOTH generations and every
    /// index shifts. Empty means "no cross-check available".
    /// </summary>
    public List<string> OptionLabels = new();

    /// <summary>Screen node identity, so a stale decision can be detected.</summary>
    public GodotObject? Screen;

    /// <summary>
    /// What makes THIS decision different from the last one on the same node.
    ///
    /// Screen identity alone is not enough for the run's own screens: the map
    /// is one long-lived node for the whole act (`NMapScreen.Instance`), so
    /// the second map of act 1 is the same object as the first, and a poll
    /// keyed on identity + option count decided nothing had changed and never
    /// asked again -- map advice appeared once and never came back
    /// (2026-08-05). Overlay screens get a fresh instance each time and are
    /// covered by the default (option count + labels) either way.
    /// </summary>
    public string Signature = "";

    /// <summary>Signature, falling back to the option list when unset.</summary>
    public string SignatureOrDefault =>
        string.IsNullOrEmpty(Signature)
            ? $"{OptionCount}:{string.Join("|", OptionLabels)}"
            : Signature;

    /// <summary>
    /// True for decisions we answer ourselves instead of asking the advisor.
    /// The loot screen is the only one: "claim everything, then proceed" is
    /// not a judgement call, and round-tripping it just made F7 stall there.
    /// </summary>
    public bool Local;

    /// <summary>The advice to display/execute when <see cref="Local"/>.</summary>
    public SimAdvice? LocalAdvice;

    /// <summary>
    /// The mod's own "this is not really a decision" verdict, for what the
    /// advisor never sees (GH #874): the crystal sphere's reveals, which it
    /// answers blind. Same meaning as the advisor's `advice.hand_back`.
    /// </summary>
    public string? HandBack;

    /// <summary>Executes "pick option i". Main thread. Returns false if it
    /// could not be executed (screen gone, index invalid).</summary>
    public Func<int, bool> Choose = _ => false;

    // MEND is a single button but each teammate is a distinct legal move.
    public int MendIndex = -1;
    public Func<int, bool>? ChooseMend;
    public int RestProceedIndex = -1;

    public string ScreenName = "";

    /// <summary>
    /// The game object behind each option, in option order, where the human's
    /// pick is detected by identity rather than by a diff (SimChoiceCapture):
    /// the <c>EventOption</c> of an event button, the <c>RestSiteOption</c> of
    /// a campfire button, the <c>CardModel</c> of a deck-select holder. Empty
    /// for every other screen.
    /// </summary>
    public List<object?> OptionRefs = new();

    /// <summary>
    /// The node the player clicks for each option, in option order, for the
    /// HUD's highlight ring (SimHighlights): a reward card's holder, a shop
    /// slot, a campfire or event button. A null entry (or a short list) is an
    /// option with nothing on screen to ring; the advice panel still names it.
    /// </summary>
    public List<Control?> OptionNodes = new();

    /// <summary>The node that skips this screen, when it has one to ring.</summary>
    public Control? SkipNode;
}

internal static class SimScreenAdvice
{
    /// <summary>
    /// Describe the decision the player is being asked right now -- the map,
    /// the top of the overlay stack, or the room underneath it -- or null when
    /// there isn't one we understand. Main thread only.
    /// </summary>
    public static SimScreenDecision? Describe()
    {
        // Mid-travel nothing on screen is a question. The room we are leaving
        // stays in the tree, visible and with an enabled Proceed, until the
        // next room's node replaces it -- and EventRoom.EnterInternal (like
        // the other rooms) preloads its assets AFTER RunManager.
        // EnterRoomInternal has pushed the new room onto the run state. In
        // that window IsCurrentRoom passes for the OLD node whenever both
        // rooms share a type: autoplay clicked a finished event's Proceed,
        // which reopened a travellable map inside the next event; both seats
        // voted on it, the run moved on with that event's card choice still
        // open and the peers diverged (#987). DescribeEvent now also checks
        // the event's identity; this guard covers every room type.
        // NMapScreen.IsTraveling is set when TravelToMapCoord starts and
        // cleared only after the new room is entered.
        if (IsTraveling())
        {
            return null;
        }

        // The map outranks the overlay stack -- exactly as the game's own
        // ActiveScreenContext.GetCurrentScreen orders them (NMapScreen.
        // IsOpen is tested BEFORE NOverlayStack.Peek).
        //
        // Opening the map only HIDES the stack: NOverlayStack._Ready wires
        // NMapScreen.Opened -> HideOverlays, and screens are popped later,
        // when the next room clears them (RunManager.ClearScreens). The
        // post-combat rewards screen is never removed on Proceed either --
        // the terminal branch just calls NMapScreen.Open (RunManager.
        // ProceedFromTerminalRewardsScreen) -- so from the first fight on,
        // a spent, invisible NRewardsScreen sat on top of the stack for
        // every map choice that followed. Peeking first meant we described
        // THAT (or, once its Proceed button was disabled, nothing at all),
        // and the map advice + route overlay never came back. Events,
        // shops and rest sites push nothing, which is why they kept
        // working (2026-08-06).
        SimScreenDecision? map = Try(DescribeMap, nameof(DescribeMap));
        if (map != null)
        {
            return map;
        }

        // An open map that is not ASKING anything is not "no decision" -- it
        // is a decision already in flight, and nothing underneath it is the
        // question. Travel starts by clearing IsTravelEnabled
        // (NMapScreen.TravelToMapCoord:1054) but the map is only closed much
        // later, by RunManager.ClearScreens on the way into the next room. In
        // that window the room we are LEAVING is still in the tree, still
        // visible and still carries an enabled Proceed -- and autoplay
        // clicked it, which runs NxxxRoom.OnProceedButtonReleased ->
        // NMapScreen.Open(). That is where "the boss fight started but the map
        // is still up, I have to close it by hand" came from (godot.log
        // 2026-08-06: `NMapScreen: Boss` immediately followed by
        // `NRestSiteRoom [rest_site:proceed]`).
        if (IsMapUp())
        {
            return null;
        }

        NOverlayStack? overlays = NOverlayStack.Instance;
        IOverlayScreen? top = overlays != null && GodotObject.IsInstanceValid(overlays)
            ? SafePeek(overlays)
            : null;

        if (top is Node node && GodotObject.IsInstanceValid(node) && node.IsInsideTree())
        {
            return Try(() => top switch
            {
                NCardRewardSelectionScreen reward => DescribeCardReward(reward),
                NChooseACardSelectionScreen choose => DescribeChooseACard(choose),
                NCardGridSelectionScreen grid => DescribeCardSelect(grid),
                NRewardsScreen loot => DescribeRewards(loot),
                NChooseARelicSelection relic => DescribeRelicChoice(relic),
                NChooseABundleSelectionScreen bundle => DescribeBundle(bundle),
                NCrystalSphereScreen sphere => DescribeCrystalSphere(sphere),
                NGameOverScreen over => DescribeGameOver(over),
                _ => null,
            }, top.GetType().Name);
        }

        // An in-hand selection is checked here, below the stack and above the
        // rooms, because that is exactly when the game accepts it: clicking a
        // hand card is refused while anything is stacked
        // (`NOverlayStack.Instance.ScreenCount > 0`, NPlayerHand.
        // OnHolderPressed), so a stacked screen genuinely outranks it.
        SimScreenDecision? handSelect = Try(DescribeHandSelect, nameof(DescribeHandSelect));
        if (handSelect != null)
        {
            return handSelect;
        }

        // The shop and the rooms are not on the overlay stack -- they are
        // the run's own screens, so they are only consulted once nothing
        // is stacked on top of them. (The map is handled above: it is the
        // one run screen the game itself ranks over the stack.)
        return Try(DescribeShop, nameof(DescribeShop))
            ?? Try(DescribeEvent, nameof(DescribeEvent))
            // Below DescribeEvent, not above it: the Fake Merchant's own event
            // can still raise ordinary option buttons (it starts a fight if
            // you call out the fakes), and those outrank the shopfront.
            ?? Try(DescribeFakeMerchant, nameof(DescribeFakeMerchant))
            ?? Try(DescribeRestSite, nameof(DescribeRestSite))
            ?? Try(DescribeTreasure, nameof(DescribeTreasure));
    }

    /// <summary>
    /// Run one describer, swallowing its errors.
    ///
    /// Deliberately per-describer rather than one guard around the whole
    /// sweep: the treasure room reads `NRelic.Model`, which THROWS while the
    /// chest is still closed, and a single outer catch turned that into "this
    /// run has no decisions at all" -- autoplay sat on a shut chest for 37 s
    /// (75 consecutive `Describe failed: Model was accessed before it was
    /// set` in godot.log, 2026-08-06) until a human clicked it. One screen
    /// misbehaving must not blind the other eight.
    /// </summary>
    private static SimScreenDecision? Try(Func<SimScreenDecision?> describe, string what)
    {
        try
        {
            return describe();
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] {what} failed: {ex.Message}");
            return null;
        }
    }

    /// <summary>The run's map screen, or null when there is no live one.</summary>
    private static NMapScreen? LiveMap()
    {
        try
        {
            NMapScreen? map = NMapScreen.Instance;
            return map != null && GodotObject.IsInstanceValid(map) ? map : null;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>True while the map screen is on top of everything else.</summary>
    private static bool IsMapUp() => LiveMap() is { IsOpen: true } map && map.IsVisibleInTree();

    private static readonly TravelGuard Travel = new();

    /// <summary>
    /// True from the start of a map move until the next room is entered,
    /// bounded per move by <see cref="TravelGuard"/> so a flag that never
    /// clears cannot stall autoplay.
    /// </summary>
    private static bool IsTraveling()
    {
        bool traveling = LiveMap()?.IsTraveling ?? false;
        int move = 0;
        if (traveling)
        {
            try
            {
                move = RunManager.Instance.DebugOnlyGetState()?.VisitedMapCoords.Count ?? 0;
            }
            catch (Exception)
            {
            }
        }
        bool suppress = Travel.Suppress(traveling, move, Time.GetTicksMsec());
        if (Travel.JustGaveUp)
        {
            Logger.Log($"[SimScreenAdvice] NMapScreen.IsTraveling held for {TravelGuard.StuckAfterMs / 1000} s; describing screens anyway for this move.");
        }
        return suppress;
    }

    /// <summary>
    /// Is the room node we just found the room the RUN thinks we are in?
    ///
    /// Room nodes outlive the room: `RunManager.EnterMapPointInternal` pops
    /// the old room from the state (`ExitCurrentRooms`) and pushes the new one
    /// (`EnterRoomInternal` -> `State.PushRoom`) well before the old node
    /// leaves the tree, so a describer keyed on `IsVisibleInTree()` alone
    /// keeps offering the PREVIOUS floor's buttons. Clicking one of those is
    /// not harmless -- a stale Proceed reopens the map over the room we just
    /// entered. The run state is the authority on which room is live.
    /// </summary>
    private static bool IsCurrentRoom(RunState? runState, RoomType type)
    {
        try
        {
            return runState?.CurrentRoom?.RoomType == type;
        }
        catch (Exception)
        {
            return false;
        }
    }

    // ------------------------------------------------------------------
    // Relic offers: the boss/Ancient relic screen and the treasure chest
    // ------------------------------------------------------------------

    /// <summary>
    /// A relic holder's model, or null when the holder exists but has not been
    /// filled in yet.
    ///
    /// `NRelic.Model` is not a nullable read -- it THROWS
    /// ("Model was accessed before it was set", NRelic.cs:89) -- and the
    /// treasure room builds its holders while the chest is still shut, so the
    /// obvious `holder.Relic.Model` blew up on every poll for as long as the
    /// chest stayed closed. Read the backing field instead: absence is a
    /// normal state of this screen, not an error.
    /// </summary>
    private static readonly FieldInfo? RelicModelField =
        typeof(NRelic).GetField("_model", BindingFlags.Instance | BindingFlags.NonPublic);

    private static RelicModel? SafeRelicModel(NRelic? relic)
    {
        try
        {
            if (relic == null || !GodotObject.IsInstanceValid(relic))
            {
                return null;
            }
            return RelicModelField != null
                ? RelicModelField.GetValue(relic) as RelicModel
                : relic.Model;
        }
        catch (Exception)
        {
            return null;
        }
    }

    private static SimScreenDecision? DescribeRelicChoice(NChooseARelicSelection screen)
    {
        List<NRelicBasicHolder> holders = UiHelper.FindAll<NRelicBasicHolder>(screen)
            .Where(h => GodotObject.IsInstanceValid(h) && h.IsEnabled && h.Visible)
            .Where(h => SafeRelicModel(h.Relic) != null)
            .ToList();
        if (holders.Count == 0)
        {
            return null;
        }

        var options = new List<Dictionary<string, object>>();
        var labels = new List<string>();
        for (int i = 0; i < holders.Count; ++i)
        {
            RelicModel relic = SafeRelicModel(holders[i].Relic)!;
            options.Add(SimRelicOptions.Option(
                i, NonCombatBridgeProtocol.PickRelicAction, relic));
            labels.Add(relic.Title.GetFormattedText());
        }

        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.BossRelicState,
            ["options"] = options,
        };
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.BossRelicState,
            State = state,
            OptionCount = holders.Count,
            OptionLabels = labels,
            Screen = screen,
            ScreenName = nameof(NChooseARelicSelection),
            OptionNodes = holders.Select(h => (Control?)h).ToList(),
            Choose = index => ClickHolder(holders, index),
        };
    }

    private const string TreasureRoomPath =
        "/root/Game/RootSceneContainer/Run/RoomContainer/TreasureRoom";

    /// <summary>
    /// The chest room. Only the relic pick is a judgement call; opening the
    /// chest and proceeding afterwards are answered here (Local) so autoplay
    /// walks the whole room instead of stopping on its mechanical steps.
    /// </summary>
    private static SimScreenDecision? DescribeTreasure()
    {
        if (Engine.GetMainLoop() is not SceneTree tree)
        {
            return null;
        }
        NTreasureRoom? room = tree.Root.GetNodeOrNull<NTreasureRoom>(TreasureRoomPath);
        if (room == null || !GodotObject.IsInstanceValid(room) || !room.IsVisibleInTree())
        {
            return null;
        }
        if (!IsCurrentRoom(RunManager.Instance.DebugOnlyGetState(), RoomType.Treasure))
        {
            return null;
        }

        // A holder whose relic is not filled in yet is scenery, not an offer:
        // the room builds them up front and `InitializeRelics` only runs once
        // the chest animation is done (NTreasureRoom.OpenChest). Since v0.113.0
        // the holders sit in one layout per relic count, all but one hidden,
        // so only IsVisibleInTree says whether a holder is on screen.
        var holders = UiHelper.FindAll<NTreasureRoomRelicHolder>(room)
            .Where(h => GodotObject.IsInstanceValid(h) && h.IsEnabled && h.IsVisibleInTree())
            .Where(h => SafeRelicModel(h.Relic) != null)
            .ToList();

        if (holders.Count == 0)
        {
            // Either the chest is still closed, or the relic is taken and the
            // room is done. Both are one-button steps, not decisions.
            NProceedButton? proceed = room.ProceedButton;
            bool canProceed = proceed != null && GodotObject.IsInstanceValid(proceed) && proceed.IsEnabled;
            NClickableControl? chest = FindChest(room);
            bool canOpen = chest != null && GodotObject.IsInstanceValid(chest) &&
                           chest.IsEnabled && chest.Visible;
            // While the relics are animating in, the room re-labels Proceed as
            // SKIP and enables it 2.5 s later (OpenChest ->
            // EnableSkipAfterDelay). Treating that as the mechanical "proceed"
            // step would throw the chest's relic away, so wait for the holders
            // instead: the only Proceed we click here is a real one.
            bool isSkip = proceed != null && GodotObject.IsInstanceValid(proceed) && proceed.IsSkip;
            if (!canOpen && (!canProceed || isSkip))
            {
                return null;
            }
            string label = canOpen ? "open the chest" : "proceed";
            return LocalDecision(
                NonCombatBridgeProtocol.TreasureState, room, nameof(NTreasureRoom),
                canOpen ? L10n.T("treasure: open the chest") : L10n.T("treasure: proceed"), label,
                index =>
                {
                    if (canOpen && chest != null && GodotObject.IsInstanceValid(chest))
                    {
                        TaskHelper.RunSafely(UiHelper.Click(chest));
                        return true;
                    }
                    if (proceed != null && GodotObject.IsInstanceValid(proceed))
                    {
                        TaskHelper.RunSafely(UiHelper.Click(proceed));
                        return true;
                    }
                    return false;
                });
        }

        if (SimMp.HasVotedOnTreasure(LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState())))
        {
            // Co-op: the relics are voted on (ties by rock-paper-scissors);
            // ours is in and the holders stay up for the others'.
            return null;
        }

        var options = new List<Dictionary<string, object>>();
        var labels = new List<string>();
        for (int i = 0; i < holders.Count; ++i)
        {
            RelicModel relic = SafeRelicModel(holders[i].Relic)!;
            options.Add(SimRelicOptions.Option(
                i, NonCombatBridgeProtocol.CollectTreasureAction, relic));
            labels.Add(relic.Title.GetFormattedText());
        }

        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.TreasureState,
            // The relic-pick head is the trained surface; the chest offers
            // the same kind of choice as the boss screen, just cheaper.
            ["surface"] = "treasure",
            ["options"] = options,
        };
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.TreasureState,
            State = state,
            OptionCount = holders.Count,
            OptionLabels = labels,
            Signature = "treasure:" + string.Join("|", labels),
            Screen = room,
            ScreenName = nameof(NTreasureRoom),
            OptionNodes = holders.Select(ChestRelicFrame).ToList(),
            Choose = index => ClickHolder(holders, index),
        };
    }

    /// <summary>
    /// What the advice frame goes around: the relic's icon, not its holder.
    /// The holder is only the click area, and since v0.113.0 it builds its
    /// NRelic at runtime at 2x from (68, 68), so the 240px icon sits off the
    /// 136px holder rect (the frame used to circle empty space top-left of it).
    /// </summary>
    private static Control? ChestRelicFrame(NTreasureRoomRelicHolder holder) =>
        holder.Relic is { } relic && GodotObject.IsInstanceValid(relic) &&
        relic.Icon is { } icon && GodotObject.IsInstanceValid(icon)
            ? icon
            : holder;

    /// <summary>
    /// The chest button. `NTreasureRoom` binds it by unique name
    /// (`%Chest`, NTreasureRoom.cs:270) while the game's own room handler
    /// reaches it as a plain child (`Chest`); try both rather than betting the
    /// whole room on one of the two spellings.
    /// </summary>
    private static NClickableControl? FindChest(NTreasureRoom room) =>
        room.GetNodeOrNull<NClickableControl>("%Chest")
        ?? room.GetNodeOrNull<NClickableControl>("Chest");

    private static bool ClickHolder<T>(List<T> holders, int index) where T : NClickableControl
    {
        if (index < 0 || index >= holders.Count)
        {
            return false;
        }
        T holder = holders[index];
        if (!GodotObject.IsInstanceValid(holder))
        {
            return false;
        }
        TaskHelper.RunSafely(UiHelper.Click(holder));
        return true;
    }

    // ------------------------------------------------------------------
    // Rest site
    // ------------------------------------------------------------------

    private const string RestSiteRoomPath =
        "/root/Game/RootSceneContainer/Run/RoomContainer/RestSiteRoom";

    private static SimScreenDecision? DescribeRestSite()
    {
        if (Engine.GetMainLoop() is not SceneTree tree)
        {
            return null;
        }
        NRestSiteRoom? room = tree.Root.GetNodeOrNull<NRestSiteRoom>(RestSiteRoomPath);
        if (room == null || !GodotObject.IsInstanceValid(room) || !room.IsVisibleInTree())
        {
            return null;
        }
        if (!IsCurrentRoom(RunManager.Instance.DebugOnlyGetState(), RoomType.RestSite))
        {
            return null;
        }

        // An option still has to be in room.Options: after a selection the
        // game drops it from the list first and swaps the buttons later
        // (UpdateRestSiteOptions), and clicking a stale button throws (#731).
        // Never re-enter a selection, including one the player started manually.
#if SPIRE_MP_M1
        if (NRun.Instance?.GlobalUi?.TargetManager is { IsInSelection: true })
        {
            return null;
        }
#endif
        var buttons = UiHelper.FindAll<NRestSiteButton>(room)
            .Where(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b.Option.IsEnabled
                && room.Options.Any(option => ReferenceEquals(option, b.Option))
#if SPIRE_MP_M1
                && (b.Option.OptionId != "MEND" || (SimMp.IsMultiplayer && SimMpM1Runtime.Enabled)))
#else
                && b.Option.OptionId != "MEND")
#endif
            .ToList();
        if (buttons.Any(b => !b.IsEnabled || !b.IsVisibleInTree()
#if SPIRE_MP_M1
                || b._executingOption
#endif
            ))
        {
            return null;
        }
        NProceedButton? proceed = room.ProceedButton;
        bool canProceed = proceed != null && GodotObject.IsInstanceValid(proceed) &&
            proceed.IsVisibleInTree() && proceed.IsEnabled;
        if (buttons.Count == 0)
        {
            // Option already taken: what is left is the proceed click.
            if (!canProceed || proceed == null)
            {
                return null;
            }
            return LocalDecision(
                NonCombatBridgeProtocol.RestSiteState, room, nameof(NRestSiteRoom),
                L10n.T("rest site: done, proceed"), "proceed",
                _ =>
                {
                    TaskHelper.RunSafely(UiHelper.Click(proceed));
                    return true;
                });
        }

        var options = new List<Dictionary<string, object>>();
        var labels = new List<string>();
        for (int i = 0; i < buttons.Count; i++)
        {
            string label = buttons[i].Option.Title.GetFormattedText();
            options.Add(new()
            {
                ["index"] = i,
                ["option_index"] = SimRestOptionSlot.Of(room, buttons[i].Option),
                ["id"] = buttons[i].Option.OptionId,
                ["action"] = NonCombatBridgeProtocol.RestOptionAction,
                ["label"] = label,
                ["description"] = buttons[i].Option.Description.GetFormattedText(),
                ["enabled"] = true,
            });
            labels.Add(label);
        }

        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        int mend = buttons.FindIndex(b => b.Option.OptionId == "MEND");
        int leave = -1;
        var nodes = buttons.Select(b => (Control?)b).ToList();
        var refs = buttons.Select(b => (object?)b.Option).ToList();
#if SPIRE_MP_M1
        // Extra campfire actions can coexist with the exit arrow.
        if (canProceed && SimMp.IsMultiplayer && SimMpM1Runtime.Enabled)
        {
            leave = buttons.Count;
            labels.Add(L10n.T("Proceed"));
            nodes.Add(proceed);
            refs.Add(null);
            options.Add(new() { ["index"] = leave, ["action"] = NonCombatBridgeProtocol.ProceedAction,
                ["label"] = labels[leave], ["enabled"] = true });
        }
#endif
        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.RestSiteState,
            ["options"] = options,
        };
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.RestSiteState,
            State = state,
            OptionCount = labels.Count,
            OptionLabels = labels,
            Signature = "rest:" + string.Join("|", buttons.Select(b => b.Option.OptionId)) +
                        (leave >= 0 ? "|proceed" : ""),
            Screen = room,
            ScreenName = nameof(NRestSiteRoom),
            OptionRefs = refs,
            OptionNodes = nodes,
            MendIndex = mend,
            RestProceedIndex = leave,
#if SPIRE_MP_M1
            ChooseMend = mend < 0 ? null : ally => TryMend(room, buttons[mend], runState, me, ally),
#endif
            Choose = index =>
            {
                if (index >= 0 && index == leave && proceed != null &&
                    GodotObject.IsInstanceValid(proceed) && proceed.IsEnabled && proceed.IsVisibleInTree())
                {
                    TaskHelper.RunSafely(UiHelper.Click(proceed));
                    return true;
                }
                return index != mend && ClickHolder(buttons, index);
            },
        };
    }

#if SPIRE_MP_M1
    private static bool TryMend(NRestSiteRoom room, NRestSiteButton button, RunState? run, Player? me, int ally)
    {
        if (run == null || me == null || !ReferenceEquals(NRestSiteRoom.Instance, room) ||
            !button.IsEnabled || button._isUnclickable || button._executingOption ||
            NRun.Instance?.GlobalUi?.TargetManager is not { IsInSelection: false } manager)
        {
            return false;
        }
        int seat = RestSiteMend.TargetSeat(run.Players.Count, run.Players.ToList().IndexOf(me), ally);
        if (seat < 0)
        {
            return false;
        }
        Player target = run.Players[seat];
        var character = room.GetCharacterForPlayer(target);
        if (character == null || !GodotObject.IsInstanceValid(character) ||
            !character.IsVisibleInTree() || !ReferenceEquals(character.Player, target))
        {
            return false;
        }

        // ForceClick starts the native choice synchronously up to SelectionFinished.
        // Only answer the picker created by this exact option. The game owns the
        // resulting network choice, heal, relic triggers and room advancement.
        button.ForceClick();
        if (!manager.IsInSelection || !ReferenceEquals(manager._nodeFilter?.Target, button.Option) ||
            !manager.AllowedToTargetNode(character))
        {
            return false;
        }
        manager.OnNodeHovered(character);
        if (!manager.IsInSelection || !ReferenceEquals(manager.HoveredNode, character))
        {
            return false;
        }
        manager.FinishTargeting(cancel: false);
        return true;
    }
#endif

    // ------------------------------------------------------------------
    // Card bundles, the crystal sphere, and the end of the run
    // ------------------------------------------------------------------

    private static SimScreenDecision? DescribeBundle(NChooseABundleSelectionScreen screen)
    {
        List<NCardBundle> bundles = UiHelper.FindAll<NCardBundle>(screen)
            .Where(b => GodotObject.IsInstanceValid(b))
            .ToList();
        if (bundles.Count == 0)
        {
            return null;
        }

        var options = new List<Dictionary<string, object>>();
        var labels = new List<string>();
        for (int i = 0; i < bundles.Count; i++)
        {
            List<CardModel> cards = bundles[i].Bundle.ToList();
            options.Add(new()
            {
                ["index"] = i,
                ["action"] = NonCombatBridgeProtocol.PickCardBundleAction,
                ["cards"] = cards.Select(c => SimStateExtractor.SerializeCard(c)).ToList(),
                ["enabled"] = true,
            });
            labels.Add(string.Join(" + ", cards.Select(c => c.Title)));
        }

        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.CardBundleState,
            ["options"] = options,
        };
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.CardBundleState,
            State = state,
            OptionCount = bundles.Count,
            OptionLabels = labels,
            Screen = screen,
            ScreenName = nameof(NChooseABundleSelectionScreen),
            OptionNodes = bundles.Select(b => (Control?)b).ToList(),
            Choose = index => ChooseBundle(screen, bundles, index),
        };
    }

    private static bool ChooseBundle(
        NChooseABundleSelectionScreen screen, List<NCardBundle> bundles, int index)
    {
        if (index < 0 || index >= bundles.Count || !GodotObject.IsInstanceValid(bundles[index]))
        {
            return false;
        }
        // Click the bundle, then confirm -- the screen shows a preview between
        // the two, so the confirm cannot be issued in the same frame.
        TaskHelper.RunSafely(ClickBundleAsync(screen, bundles[index]));
        return true;
    }

    private static async System.Threading.Tasks.Task ClickBundleAsync(
        NChooseABundleSelectionScreen screen, NCardBundle bundle)
    {
        await UiHelper.Click(bundle.Hitbox);
        await System.Threading.Tasks.Task.Delay(500);
        if (!GodotObject.IsInstanceValid(screen))
        {
            return;
        }
        NConfirmButton? confirm = UiHelper.FindFirst<NConfirmButton>(screen);
        if (confirm != null && GodotObject.IsInstanceValid(confirm))
        {
            await UiHelper.Click(confirm);
        }
    }

    /// <summary>
    /// The crystal sphere, answered locally: proceed once the screen offers
    /// it, otherwise divine a cell. Which cell: with an advisor that
    /// advertises <c>capabilities.crystal_sphere</c>, its pick -- its digger,
    /// or the #872 rule when the digger cannot answer
    /// (<see cref="AskThenRevealAsync"/>); otherwise, and whenever the
    /// advisor's answer is not a usable cell, the one
    /// <see cref="CrystalSpherePick"/> names (a fixed block order that can
    /// uncover the 4x4 relic, GH #872).
    ///
    /// The decision stays LOCAL even when the advisor is asked: the takeover
    /// has no fallback for a non-local decision whose reply is a hand_back or
    /// never comes, and F7 must not stall here. The ask lives inside Choose,
    /// bounded by <see cref="SphereAskWaitMs"/>.
    /// </summary>
    private static SimScreenDecision? DescribeCrystalSphere(NCrystalSphereScreen screen)
    {
        Control? cells = screen.GetNodeOrNull<Control>("%Cells");
        List<NCrystalSphereCell> hidden = cells == null
            ? new List<NCrystalSphereCell>()
            : UiHelper.FindAll<NCrystalSphereCell>(cells)
                .Where(c => GodotObject.IsInstanceValid(c) && c.Visible && c.Entity.IsHidden)
                .ToList();
        NProceedButton? proceed = screen.GetNodeOrNull<NProceedButton>("%ProceedButton");
        bool canProceed = proceed != null && GodotObject.IsInstanceValid(proceed) && proceed.IsEnabled;

        // A look at the minigame on every poll, so divinations_total is the
        // count the screen opened with, not the count when F7 first asks.
        SimCrystalSphereScreenHandler.Divinations(screen);

        // Nothing revealed and nothing to click: the outcome is still
        // animating. That is a wait, not a decision. So is an ask in flight,
        // or its click not yet landed: describing the same reveal again would
        // let autoplay divine twice.
        if ((hidden.Count == 0 && !canProceed) || SphereAskPending(screen, hidden.Count))
        {
            return null;
        }

        bool reveal = hidden.Count > 0 && !canProceed;
        int pick = reveal
            ? CrystalSpherePick.Pick(hidden.Select(c => (c.Entity.X, c.Entity.Y)).ToList())
            : -1;
        string blockOrder = reveal
            ? $"reveal cell ({hidden[pick].Entity.X},{hidden[pick].Entity.Y})"
            : "proceed";
        bool askAdvisor = reveal && SimAdvisor.AdvisorCrystalSphereCapability >= 1;
        // Asking, the cell is not known until the reply: the label says who
        // picks it, and the click itself is logged with its cell.
        string label = askAdvisor ? "reveal the advisor's cell" : blockOrder;
        string blockOrderText = reveal
            ? L10n.F("reveal cell ({0},{1})", hidden[pick].Entity.X, hidden[pick].Entity.Y)
            : L10n.T("proceed");
        string note = askAdvisor
            ? L10n.F("crystal sphere: the advisor picks the cell (its digger, or the #872 rule when the digger cannot answer); without an answer, {0} (fixed 3x3 block order)", blockOrderText)
            : L10n.F("crystal sphere: {0} (fixed 3x3 block order; the board's contents are not read)", blockOrderText);
        SimScreenDecision decision = LocalDecision(
            NonCombatBridgeProtocol.CrystalSphereState, screen, nameof(NCrystalSphereScreen),
            note, label,
            _ =>
            {
                if (askAdvisor)
                {
                    TaskHelper.RunSafely(AskThenRevealAsync(screen, hidden, pick));
                    return true;
                }
                if (reveal)
                {
                    SelectBigDivination(screen);
                    return ClickHolder(hidden, pick);
                }
                if (proceed != null && GodotObject.IsInstanceValid(proceed))
                {
                    TaskHelper.RunSafely(UiHelper.Click(proceed));
                    return true;
                }
                return false;
            },
            // Every reveal is a fresh decision on the same node with the same
            // label; without the count in the signature the poll (and the
            // runaway guard) would read the second reveal as the first one
            // repeating.
            signature: $"crystal_sphere:{label}:{hidden.Count}");
        // No HandBack: the reveal now follows a policy (GH #872), so F7 plays
        // it under the default `pause_on: "unsupported"`. A player who wants to
        // read the board themselves lists "CrystalSphere" in `pause_on`.
        return decision;
    }

    /// <summary>How long F7 waits for the advisor before it plays
    /// CrystalSpherePick instead.</summary>
    private const int SphereAskWaitMs = 3000;

    /// <summary>How long after the click the same hidden count still reads
    /// as "not landed yet" (the click itself is a few frames).</summary>
    private const int SphereClickSettleMs = 1500;

    /// <summary>Past this, a pending ask is forgotten whatever its state:
    /// the backstop that keeps this screen from ever reading as a wait for
    /// good.</summary>
    private const int SphereAskCeilingMs = SphereAskWaitMs + SphereClickSettleMs + 1500;

    // The one ask in flight (main thread only). Token 0 = none.
    private static int _sphereAskToken;
    private static GodotObject? _sphereAskScreen;
    private static int _sphereAskHidden;
    private static ulong _sphereAskStartedMs;
    private static ulong _sphereAskClickedMs;

    /// <summary>
    /// True while an ask for this screen is out, or its click has not landed
    /// (the hidden count has not moved) within <see cref="SphereClickSettleMs"/>.
    /// Never past <see cref="SphereAskCeilingMs"/>.
    /// </summary>
    private static bool SphereAskPending(NCrystalSphereScreen screen, int hiddenNow)
    {
        if (_sphereAskToken == 0)
        {
            return false;
        }
        ulong now = Time.GetTicksMsec();
        bool pending = ReferenceEquals(_sphereAskScreen, screen) &&
                       now - _sphereAskStartedMs < SphereAskCeilingMs &&
                       (_sphereAskClickedMs == 0 ||
                        (hiddenNow == _sphereAskHidden && now - _sphereAskClickedMs < SphereClickSettleMs));
        if (!pending)
        {
            ForgetSphereAsk();
        }
        return pending;
    }

    private static int _sphereAskCounter;

    /// <summary>
    /// F7 on a Crystal Sphere reveal with a capable advisor: send the board
    /// (the agent lane's `crystal_sphere` message plus the envelope), wait up
    /// to <see cref="SphereAskWaitMs"/>, and divine the advisor's cell; on a
    /// hand_back, no reply, an unusable index or no advisor, divine
    /// <paramref name="fallback"/> (CrystalSpherePick's). Started on the main
    /// thread; Godot's synchronization context brings the continuation back
    /// there for the click. Big tool only, as every played reveal.
    /// </summary>
    private static async System.Threading.Tasks.Task AskThenRevealAsync(
        NCrystalSphereScreen screen, List<NCrystalSphereCell> hidden, int fallback)
    {
        CrystalSphereWire.Takeover atAsk = SimAdvisor.Instance.TakeoverNow();
        int token = ++_sphereAskCounter;
        _sphereAskToken = token;
        _sphereAskScreen = screen;
        _sphereAskHidden = hidden.Count;
        _sphereAskStartedMs = Time.GetTicksMsec();
        _sphereAskClickedMs = 0;

        int advised = -1;
        string? advisedPolicy = null;
        string why = "no advisor to ask";
        try
        {
            Dictionary<string, object> state =
                SimCrystalSphereScreenHandler.BuildState(screen, hidden, proceedOffered: false);
            RunState? runState = RunManager.Instance.DebugOnlyGetState();
            SimStateExtractor.ApplyEnvelope(state, runState, LocalContext.GetMe(runState));
            var reply = new System.Threading.Tasks.TaskCompletionSource<JsonElement>(
                System.Threading.Tasks.TaskCreationOptions.RunContinuationsAsynchronously);
            string? requestId = SimAdvisor.SendSideAdviceRequest(
                state, CrystalSphereWire.AdviceFor, root => reply.TrySetResult(root.Clone()));
            if (requestId != null)
            {
                System.Threading.Tasks.Task done = await System.Threading.Tasks.Task.WhenAny(
                    reply.Task, System.Threading.Tasks.Task.Delay(SphereAskWaitMs));
                if (done == reply.Task)
                {
                    advised = CrystalSphereWire.AdvisedIndex(reply.Task.Result, hidden.Count);
                    advisedPolicy = CrystalSphereWire.AdvisedPolicy(reply.Task.Result);
                    why = "the advisor's answer named no usable cell";
                }
                else
                {
                    BridgeServer.Instance.CancelAdviceRequest(requestId);
                    why = $"no answer within {SphereAskWaitMs / 1000} s";
                }
            }
        }
        catch (Exception ex)
        {
            advised = -1;
            why = $"the ask failed ({ex.Message})";
        }

        if (NGame.IsMainThread())
        {
            RevealAfterAsk(screen, hidden, token, atAsk, advised, advisedPolicy, fallback, why);
        }
        else
        {
            // Godot's context should have brought us back; if not, the
            // click (and the ask's bookkeeping) still belongs on the main thread.
            int a = advised;
            string? p = advisedPolicy;
            string w = why;
            Callable.From(() => RevealAfterAsk(screen, hidden, token, atAsk, a, p, fallback, w)).CallDeferred();
        }
    }

    /// <summary>The click that ends <see cref="AskThenRevealAsync"/>. Main thread.</summary>
    private static void RevealAfterAsk(
        NCrystalSphereScreen screen, List<NCrystalSphereCell> hidden, int token,
        CrystalSphereWire.Takeover atAsk, int advised, string? advisedPolicy, int fallback, string why)
    {
        // The backstop gave up on this ask, so the screen has been described
        // (and maybe played) again without it: clicking now could divine twice.
        if (_sphereAskToken != token || !GodotObject.IsInstanceValid(screen))
        {
            Logger.Log("[SimScreenAdvice] Crystal sphere: the ask was given up; not clicking.");
            return;
        }
        // The player took over (F7 / autobattle toggled) or Advisor mode was
        // left while the ask was out: a divination is theirs to spend now.
        if (!CrystalSphereWire.MayStillClick(atAsk, SimAdvisor.Instance.TakeoverNow()))
        {
            Logger.Log("[SimScreenAdvice] Crystal sphere: autoplay or the mode changed during the ask; not clicking.");
            ForgetSphereAsk();
            return;
        }
        try
        {
            int index = advised >= 0 ? advised : fallback;
            if (advised < 0)
            {
                Logger.Log($"[SimScreenAdvice] Crystal sphere: {why}; playing the block order.");
            }
            NCrystalSphereCell cell = hidden[index];
            if (!GodotObject.IsInstanceValid(cell) || !cell.Entity.IsHidden)
            {
                // Revealed meanwhile (the player clicked): describe afresh.
                ForgetSphereAsk();
                return;
            }
            SimActionLog.Note(L10n.F("crystal sphere: reveal cell ({0},{1}) ({2})", cell.Entity.X, cell.Entity.Y,
                CrystalSphereWire.ClickSource(advised >= 0, advisedPolicy)));
            _sphereAskClickedMs = Time.GetTicksMsec();
            SelectBigDivination(screen);
            if (!ClickHolder(hidden, index))
            {
                ForgetSphereAsk();
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Crystal sphere: the reveal failed: {ex.Message}");
            ForgetSphereAsk();
        }
    }

    private static void ForgetSphereAsk()
    {
        _sphereAskToken = 0;
        _sphereAskScreen = null;
    }

    /// <summary>
    /// Make sure the Big (3x3) tool is selected before a reveal. Both
    /// <see cref="CrystalSpherePick"/> (F7) and the driver lane's block order
    /// assume the Big tool. The minigame starts on Big, but the player may
    /// have switched to Small before either took over. This goes through the
    /// screen's own button handler (decomp:
    /// NCrystalSphereScreen.SetBigDivination: outline swap plus
    /// CrystalSphereMinigame.SetTool(Big)), which is idempotent and runs
    /// synchronously, so the click that follows uses the Big tool.
    /// </summary>
    internal static void SelectBigDivination(NCrystalSphereScreen screen)
    {
        Node? big = screen.GetNodeOrNull<Node>("%BigDivinationButton");
        if (big != null && GodotObject.IsInstanceValid(big))
        {
            screen.Call(NCrystalSphereScreen.MethodName.SetBigDivination, big);
        }
    }

    /// <summary>
    /// The run is over. Not a decision, and deliberately NOT clicked: leaving
    /// the game-over screen is the player's call, and autoplay clicking
    /// through it would bury the one screen they wanted to read. Describing it
    /// is what lets autoplay stop cleanly instead of sitting on it.
    /// </summary>
    private static SimScreenDecision? DescribeGameOver(NGameOverScreen screen) =>
        new()
        {
            AdviceFor = "game_over",
            OptionCount = 0,
            Screen = screen,
            ScreenName = nameof(NGameOverScreen),
            Local = true,
            LocalAdvice = new SimAdvice { Note = L10n.T("run over — autoplay stopped") },
            Choose = _ => false,
        };

    /// <summary>A one-button decision we answer ourselves, no round trip.</summary>
    private static SimScreenDecision LocalDecision(
        string adviceFor, GodotObject screen, string screenName,
        string note, string label, Func<int, bool> choose, string? signature = null) =>
        new()
        {
            AdviceFor = adviceFor,
            OptionCount = 1,
            OptionLabels = new List<string> { label },
            Signature = signature ?? $"{adviceFor}:{label}",
            Screen = screen,
            ScreenName = screenName,
            Local = true,
            LocalAdvice = new SimAdvice
            {
                Note = note,
                Best = new SimBestAction { Action = "choose", Index = 0, Label = label },
                Options = { new SimAdviceOption { Label = label, IsBest = true } },
            },
            Choose = choose,
        };

    private static IOverlayScreen? SafePeek(NOverlayStack overlays)
    {
        try
        {
            return overlays.Peek();
        }
        catch (Exception)
        {
            // Peek throws on an empty stack in some builds; absence is normal.
            return null;
        }
    }

    // ------------------------------------------------------------------
    // Event rooms (which option to take)
    // ------------------------------------------------------------------

    private const string EventRoomPath = "/root/Game/RootSceneContainer/Run/RoomContainer/EventRoom";

    private static readonly FieldInfo? EventRoomEventField =
        typeof(NEventRoom).GetField("_event", BindingFlags.Instance | BindingFlags.NonPublic);

    /// <summary>
    /// Is this event node showing the event the run is in? IsCurrentRoom only
    /// compares room types, and the previous event's node outlives its room:
    /// the next event is pushed onto the run state before its assets preload
    /// and its node replaces the old one (EventRoom.EnterInternal), so between
    /// two events the old node passes that check (#987). Unknown (the field
    /// renamed in a game update, a non-event room) counts as current, which
    /// is the behaviour before this check.
    /// </summary>
    private static bool IsCurrentEvent(Node room)
    {
        try
        {
            if (room is not NEventRoom node ||
                EventRoomEventField?.GetValue(node) is not EventModel shown ||
                RunManager.Instance.DebugOnlyGetState()?.CurrentRoom is not EventRoom live)
            {
                return true;
            }
            return shown.Id.Equals(live.CanonicalEvent.Id);
        }
        catch (Exception)
        {
            return true;
        }
    }

    // v0.115 tracks each player's pending event effect separately. Older builds
    // don't expose this state, so keep the UI and vote checks on those builds.
    private static readonly MethodInfo? PlayerEventStateMethod =
        typeof(EventSynchronizer).GetMethod("GetPlayerEventState",
            BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public,
            null, new[] { typeof(Player) }, null);
    private static readonly FieldInfo? LastOptionTaskField =
        PlayerEventStateMethod?.ReturnType.GetField("lastOptionTask",
            BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    private static bool EventOptionResolving(Player? me)
    {
        if (me == null || LastOptionTaskField == null || PlayerEventStateMethod == null)
        {
            return false;
        }
        object? state = PlayerEventStateMethod.Invoke(RunManager.Instance.EventSynchronizer, new object[] { me });
        return state != null && LastOptionTaskField.GetValue(state) is System.Threading.Tasks.Task { IsCompleted: false };
    }

    private static SimScreenDecision? DescribeEvent()
    {
        if (Engine.GetMainLoop() is not SceneTree tree)
        {
            return null;
        }
        Node? room = tree.Root.GetNodeOrNull(EventRoomPath);
        if (room == null || !GodotObject.IsInstanceValid(room) ||
            room is CanvasItem ci && !ci.IsVisibleInTree())
        {
            return null;
        }
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        if (runState?.CurrentRoom is not EventRoom live || !IsCurrentEvent(room))
        {
            return null;
        }
        Player? me = LocalContext.GetMe(runState);
        EventModel ev = live.LocalMutableEvent;
        List<NEventOptionButton> options = UiHelper.FindAll<NEventOptionButton>(room)
            .Where(o => GodotObject.IsInstanceValid(o) && !o.IsQueuedForDeletion() &&
                o.IsVisibleInTree() && o.IsEnabled && !o.Option.IsLocked &&
                ReferenceEquals(o.Event, ev) &&
                (ev.IsFinished ? o.Option.IsProceed : ev.CurrentOptions.Contains(o.Option)))
            .ToList();
        EventPageAction action = EventPageRule.Evaluate(EventOptionResolving(me), ev.IsFinished,
            SimMp.HasVotedOnEvent(me), options.Count, options.Count == 1 && options[0].Option.IsProceed);
        if (action == EventPageAction.Wait)
        {
            return null;
        }
        if (action == EventPageAction.Proceed)
        {
            string label = L10n.T("Proceed");
            var proceed = LocalDecision(NonCombatBridgeProtocol.EventState, room, nameof(NEventRoom),
                label, label, index => ChooseEventOption(room, options, index),
                $"event:{ev.Id.Entry}:{EventPageKey(runState)}:proceed");
            proceed.OptionRefs.Add(options[0].Option);
            proceed.OptionNodes.Add(options[0]);
            return proceed;
        }
        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.EventState,
            ["options"] = SimEventRoomHandler.EventOptions(options),
        };
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.EventState,
            State = state,
            OptionCount = options.Count,
            // Same node across every event room in the run, and an event's
            // later page can offer the same NUMBER of options as its first --
            // and the same KEYS, too: a multi-page event is page after page of
            // a lone "PROCEED". The page's own description key is what
            // actually distinguishes them, and without it every page of such
            // an event looks like the first one repeating.
            Signature = $"event:{EventPageKey(runState)}:" +
                        string.Join("|", options.Select(o => o.Option.TextKey)),
            Screen = room,
            ScreenName = "NEventRoom",
            OptionRefs = options.Select(o => (object?)o.Option).ToList(),
            OptionNodes = options.Select(o => (Control?)o).ToList(),
            Choose = index => ChooseEventOption(room, options, index),
        };
    }

    // ------------------------------------------------------------------
    // The Fake Merchant (the one event with no event buttons)
    // ------------------------------------------------------------------

    /// <summary>
    /// `FakeMerchant` is the ONLY event in v0.107.1 with
    /// <c>EventLayoutType.Custom</c> (every other one is Normal or Combat), and
    /// its custom node puts a merchant shopfront in an event room instead of
    /// the usual option buttons. Both generic describers miss it:
    /// `DescribeShop` looks up the `MerchantRoom` node by path and this is an
    /// `EventRoom`, and `DescribeEvent` finds zero `NEventOptionButton`s.
    ///
    /// Missing it was a hard stall -- run 007 of the ascension climb sat in
    /// front of it for 180 s, and because `current_run.save` is written on
    /// entering the room, every resume walked straight back into the same
    /// event: a resume LOOP. So while the merchant is up this always returns
    /// a decision, and Leave is always enabled.
    ///
    /// Described as the engine presents it (GH #1607): a `shop` named by
    /// `event_name` FAKE_MERCHANT, option 0 leaves and 1..n buy a stocked,
    /// affordable fake relic -- the SAME options the F7 autopilot sends
    /// (`SimEventRoomHandler.FakeMerchantShopOptions`), so the two lanes
    /// cannot disagree. Throwing a Foul Potion stays the player's own move:
    /// no deployed policy was trained on out-of-combat potion use.
    /// </summary>
    private static SimScreenDecision? DescribeFakeMerchant()
    {
        if (Engine.GetMainLoop() is not SceneTree tree)
        {
            return null;
        }
        Node? room = tree.Root.GetNodeOrNull(EventRoomPath);
        if (room == null || !GodotObject.IsInstanceValid(room) ||
            room is CanvasItem ci && !ci.IsVisibleInTree())
        {
            return null;
        }
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        if (!IsCurrentRoom(runState, RoomType.Event))
        {
            return null;
        }
        NFakeMerchant? merchant = UiHelper.FindFirst<NFakeMerchant>(room);
        if (merchant == null || !GodotObject.IsInstanceValid(merchant) ||
            !merchant.IsVisibleInTree())
        {
            return null;
        }

        Player? me = LocalContext.GetMe(runState);
        NMerchantInventory inventory = merchant.Inventory;
        if (inventory == null || !GodotObject.IsInstanceValid(inventory))
        {
            return FakeMerchantLeaveDecision(merchant, L10n.T("fake merchant: no shopfront — leave"));
        }

        List<NMerchantSlot> slots = SimEventRoomHandler.FakeMerchantPurchasable(merchant);
        if (slots.Count == 0)
        {
            return FakeMerchantLeaveDecision(merchant, L10n.T("fake merchant: nothing left to buy — leave"));
        }
        List<Dictionary<string, object>> options = SimEventRoomHandler.FakeMerchantShopOptions(slots);

        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.ShopState,
            ["options"] = options,
            ["player_gold"] = me?.Gold ?? 0,
            ["stock"] = SimEventRoomHandler.FakeMerchantStock(merchant, slots),
            ["event_name"] = SimEventRoomHandler.FakeMerchantEventId,
        };
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.ShopState,
            State = state,
            OptionCount = options.Count,
            // No OptionLabels, as the shop: the advisor names a relic by its
            // display name, the options by their id. A purchase spends gold and
            // empties a slot; each is a new decision.
            Signature = $"fakemerchant:{me?.Gold ?? 0}:" +
                        string.Join("|", options.Select(o => o.TryGetValue("label", out object? l) ? l : "?")),
            Screen = merchant,
            ScreenName = nameof(NFakeMerchant),
            OptionNodes = new List<Control?> { null }.Concat(slots.Select(s => (Control?)s)).ToList(),
            Choose = index => ChooseFakeMerchantOption(merchant, slots, index),
        };
    }

    private static SimScreenDecision FakeMerchantLeaveDecision(NFakeMerchant merchant, string label) =>
        LocalDecision(
            NonCombatBridgeProtocol.ShopState, merchant, nameof(NFakeMerchant),
            label, "leave",
            _ =>
            {
                TaskHelper.RunSafely(LeaveFakeMerchantAsync(merchant));
                return true;
            });

    /// <summary>Index 0 leaves; 1..n buy the corresponding relic slot.</summary>
    private static bool ChooseFakeMerchantOption(NFakeMerchant merchant, List<NMerchantSlot> slots, int index)
    {
        if (!GodotObject.IsInstanceValid(merchant) || index < 0 || index > slots.Count)
        {
            return false;
        }
        if (index == 0)
        {
            TaskHelper.RunSafely(LeaveFakeMerchantAsync(merchant));
            return true;
        }
        NMerchantSlot slot = slots[index - 1];
        if (!GodotObject.IsInstanceValid(slot) || slot.Entry is not { IsStocked: true, EnoughGold: true })
        {
            return false;
        }
        TaskHelper.RunSafely(SimEventRoomHandler.BuyFromFakeMerchantAsync(merchant, slot, CancellationToken.None));
        return true;
    }

    /// <summary>
    /// Close the shopfront, then Proceed -- the same two-step the real shop
    /// needs, for the same reason: `OpenInventory` disables the Proceed button
    /// until the inventory reports itself closed (NFakeMerchant.cs:338-352).
    /// Proceed is wired to `HideScreen`, which opens the map
    /// (NFakeMerchant.cs:328), so this is what ends the event.
    /// </summary>
    private static async System.Threading.Tasks.Task LeaveFakeMerchantAsync(NFakeMerchant merchant)
    {
        NBackButton? back = UiHelper.FindFirst<NBackButton>(merchant);
        if (back != null && GodotObject.IsInstanceValid(back) && back.IsVisibleInTree())
        {
            await UiHelper.Click(back);
            await System.Threading.Tasks.Task.Delay(300);
        }
        if (!GodotObject.IsInstanceValid(merchant))
        {
            return;
        }
        NProceedButton? proceed = merchant.GetNodeOrNull<NProceedButton>("%ProceedButton");
        if (proceed != null && GodotObject.IsInstanceValid(proceed))
        {
            await UiHelper.Click(proceed);
        }
    }

    /// <summary>
    /// Which page of the event we are on, as its description's loc key.
    /// Empty when the room is between pages or is not an event after all.
    /// </summary>
    private static string EventPageKey(RunState? runState)
    {
        try
        {
            if (runState?.CurrentRoom is EventRoom room)
            {
                return room.LocalMutableEvent.Description?.LocEntryKey ?? "";
            }
        }
        catch (Exception)
        {
            // Between pages the event synchronizer has no local event yet.
        }
        return "";
    }

    private static bool ChooseEventOption(Node room, List<NEventOptionButton> options, int index)
    {
        // Use the same filtered list that produced the decision. Retired buttons
        // can still occupy index zero in the scene tree during a page change.
        if (!GodotObject.IsInstanceValid(room) || !ReferenceEquals(NEventRoom.Instance, room) ||
            index < 0 || index >= options.Count)
        {
            return false;
        }
        var button = options[index];
        if (!GodotObject.IsInstanceValid(button) || button.IsQueuedForDeletion() ||
            !button.IsVisibleInTree() || !button.IsEnabled || button.Option.IsLocked)
        {
            return false;
        }
        TaskHelper.RunSafely(UiHelper.Click(button));
        return true;
    }

    // ------------------------------------------------------------------
    // Shop (what to buy with the gold you have)
    // ------------------------------------------------------------------

    private static SimScreenDecision? DescribeShop()
    {
        // By type, not by node path: v0.113.0 renamed the room node
        // (SimRoomNodes.MerchantRoom).
        NMerchantRoom? room = SimRoomNodes.MerchantRoom();
        if (room == null || !room.IsVisibleInTree())
        {
            return null;
        }
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        if (runState == null || !IsCurrentRoom(runState, RoomType.Shop))
        {
            return null;
        }
        // Leaving takes two clicks 300 ms apart (close the shopfront, then
        // proceed), and the 500 ms poll lands inside that window: it saw a
        // closed inventory, re-opened it, and the Proceed we were about to
        // click is disabled while the inventory is open. Observed live
        // 2026-08-06 -- harmless that time because the proceed still landed,
        // but it is a loop waiting to happen. While a leave is in flight the
        // shop is not a decision.
        if (ReferenceEquals(_leavingShop, room))
        {
            return null;
        }

        Player? me = LocalContext.GetMe(runState);

        // Show the stock ONCE per visit. Purchases go straight through the
        // merchant entry (the same call the autopilot handler makes), which
        // needs no UI at all -- so in advisor mode the shop was bought out
        // from behind a closed shopfront and the human watched the AI stare
        // at the merchant (reported 2026-08-06). But re-opening on every
        // poll trapped the human IN the shopfront: their back arrow closed
        // it and the next 500 ms poll shoved it open again (reported
        // 2026-08-21). One forced open per room instance; after that the
        // human owns the shopfront, and slot enumeration below works against
        // a closed inventory anyway.
        if (!room.Inventory.IsOpen && !ReferenceEquals(_shopfrontOpenedFor, room))
        {
            Logger.Log("[SimScreenAdvice] Opening the merchant inventory (once per visit).");
            _shopfrontOpenedFor = room;
            room.OpenInventory();
        }

        // Same legality filter as the autopilot handler, including the
        // potion gate (full belt, Sozu: an unbuyable potion would otherwise
        // be offered as advice the player cannot act on).
        List<NMerchantSlot> slots = room.Inventory.GetAllSlots()
            .Where(slot => slot.Entry.IsStocked && slot.Entry.EnoughGold
                && !(me != null && slot.Entry is MerchantPotionEntry p && !SimPotionRules.CanProcure(me, p.Model)))
            .ToList();
        if (slots.Count == 0)
        {
            // Nothing affordable left. There is no judgement here, but there
            // IS still a step -- and returning null used to leave autoplay
            // parked in front of a merchant it could not buy from, now with an
            // open shopfront in the way.
            return LocalDecision(
                NonCombatBridgeProtocol.ShopState, room, nameof(NMerchantRoom),
                L10n.T("shop: nothing left to buy — leave"), "leave shop",
                _ =>
                {
                    TaskHelper.RunSafely(LeaveShopAsync(room));
                    return true;
                });
        }

        var options = new List<Dictionary<string, object>>
        {
            new()
            {
                ["index"] = 0,
                ["id"] = NonCombatBridgeProtocol.LeaveShopAction,
                ["action"] = NonCombatBridgeProtocol.LeaveShopAction,
                ["label"] = "Leave shop",
                ["enabled"] = true,
            },
        };
        options.AddRange(slots.Select((slot, i) => SimShopRoomHandler.ShopOption(slot, i + 1)));

        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.ShopState,
            ["options"] = options,
            ["player_gold"] = me?.Gold ?? 0,
        };
        int? purgeCost = SimShopRoomHandler.SafePurgeCost(slots);
        if (purgeCost.HasValue)
        {
            state["purge_cost"] = purgeCost.Value;
        }
        // Blitz (v0.113.0+): free wares, a fixed number of picks. Gold never
        // moves there, so the count also keys the signature below.
        int? blitzLeft = SimBlitzShop.ChoicesRemaining(room.Inventory.Inventory);
        if (blitzLeft.HasValue)
        {
            state["blitz_choices_remaining"] = blitzLeft.Value;
        }
        // The WHOLE shopfront (sold-out and unaffordable slots included) for
        // the workbench mirror; `options` above stays purchasable-only
        // because it is what the policy ranks.
        try
        {
            state["stock"] = room.Inventory.GetAllSlots()
                .Select(SimShopRoomHandler.ShopStockRow)
                .ToList();
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] shop stock serialization failed: {ex.Message}");
        }
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.ShopState,
            State = state,
            OptionCount = options.Count,
            // Gold too: buying does not always shrink the stock (a purge
            // leaves the slot count alone), but it always spends.
            Signature = $"shop:{me?.Gold ?? 0}:{blitzLeft?.ToString() ?? "-"}:" +
                        string.Join("|", options.Select(o => o.TryGetValue("id", out object? id) ? id : "?")),
            Screen = room,
            ScreenName = nameof(NMerchantRoom),
            // Option 0 is "leave" (no slot); the slots follow in option order.
            OptionNodes = new List<Control?> { null }.Concat(slots.Select(s => (Control?)s)).ToList(),
            Choose = index => ChooseShopOption(room, slots, index),
        };
    }

    /// <summary>
    /// Index 0 is "leave shop" (click proceed); 1..n buy the corresponding
    /// slot through the game's own purchase entry point, the same one the
    /// autopilot handler calls. Anything the purchase opens (Dolly's Mirror's
    /// card select, Orrery's rewards) simply becomes the next decision the
    /// advisor describes, so no screen-drain pump is needed here.
    /// </summary>
    private static bool ChooseShopOption(NMerchantRoom room, List<NMerchantSlot> slots, int index)
    {
        if (!GodotObject.IsInstanceValid(room))
        {
            return false;
        }
        if (index <= 0)
        {
            if (!GodotObject.IsInstanceValid(room.ProceedButton))
            {
                return false;
            }
            TaskHelper.RunSafely(LeaveShopAsync(room));
            return true;
        }
        int slotIndex = index - 1;
        if (slotIndex >= slots.Count)
        {
            return false;
        }
        NMerchantSlot slot = slots[slotIndex];
        if (!slot.Entry.IsStocked || !slot.Entry.EnoughGold)
        {
            return false;
        }
        TaskHelper.RunSafely(SimGameApi.Purchase(slot.Entry, room.Inventory.Inventory));
        return true;
    }

    /// <summary>
    /// Shut the shopfront, then proceed -- the order the game's own handler
    /// uses. `OpenInventory` disables the room's Proceed button until the
    /// inventory reports itself closed (NMerchantRoom.cs:302-312), so leaving
    /// straight from an open inventory would force a click on a button the
    /// room considers unavailable.
    /// </summary>
    private static async System.Threading.Tasks.Task LeaveShopAsync(NMerchantRoom room)
    {
        // Claim the in-flight flag HERE, not at the call sites. It was set by
        // the "Leave shop" option only, and both live exits went through the
        // other door -- the "nothing left to buy" local decision -- so the
        // shopfront reopened anyway (2026-08-06). One owner, no caller can
        // forget. Runs synchronously: RunSafely starts the task inline and
        // there is no await above this line.
        _leavingShop = room;
        try
        {
            NBackButton? back = UiHelper.FindFirst<NBackButton>(room);
            if (back != null && GodotObject.IsInstanceValid(back) && back.IsVisibleInTree())
            {
                await UiHelper.Click(back);
                await System.Threading.Tasks.Task.Delay(300);
            }
            if (GodotObject.IsInstanceValid(room) && GodotObject.IsInstanceValid(room.ProceedButton))
            {
                await UiHelper.Click(room.ProceedButton);
            }
        }
        finally
        {
            // Always released, including on failure: the shop then becomes a
            // decision again and the leave is simply retried, rather than the
            // room going permanently undescribed.
            if (ReferenceEquals(_leavingShop, room))
            {
                _leavingShop = null;
            }
        }
    }

    /// <summary>The shop whose two-click exit is currently in flight.</summary>
    private static NMerchantRoom? _leavingShop;

    /// <summary>The shop room whose shopfront we already force-opened once;
    /// afterwards the human may close it without us re-opening it.</summary>
    private static NMerchantRoom? _shopfrontOpenedFor;

    // ------------------------------------------------------------------
    // Map (which node to walk to next)
    // ------------------------------------------------------------------

    /// <summary>
    /// Advisor-mode twin of the autopilot's map_select: the reachable next
    /// nodes, offered only while the map is open AND travellable (it can be
    /// peeked at from inside a room, where nothing can be walked to).
    /// </summary>
    private static SimScreenDecision? DescribeMap()
    {
        NMapScreen? map = LiveMap();
        if (map == null || !map.IsOpen || !map.IsVisibleInTree() || !map.IsTravelEnabled)
        {
            return null;
        }
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        if (runState == null || SimMp.HasVotedOnMap(LocalContext.GetMe(runState)))
        {
            // Co-op: our vote is in; the map stays open for the others'.
            return null;
        }
        List<NMapPoint> available = SimMapHandler.AvailableNodes(map, runState);
        if (available.Count == 0)
        {
            return null;
        }

        // Same node shape as the autopilot's map_select.
        List<Dictionary<string, object>> nodes = available.Select((p, i) => new Dictionary<string, object>
        {
            ["index"] = i,
            ["type"] = p.Point.PointType.ToString(),
            ["row"] = p.Point.coord.row,
            ["col"] = p.Point.coord.col,
        }).ToList();

        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = "map_select",
            ["nodes"] = nodes,
            ["map"] = SimStateExtractor.SerializeMapGraph(runState),
        };
        SimStateExtractor.ApplyEnvelope(state, runState, LocalContext.GetMe(runState));

        // The map node lives for the whole act, so its identity cannot tell
        // two map decisions apart; the visit count plus the offer can.
        string offered = string.Join("|", available.Select(p => $"{p.Point.coord.col},{p.Point.coord.row}"));
        return new SimScreenDecision
        {
            AdviceFor = "map_select",
            State = state,
            OptionCount = available.Count,
            Signature = "map:" + runState.VisitedMapCoords.Count + ":" + offered,
            Screen = map,
            ScreenName = nameof(NMapScreen),
            Choose = ChooseMapNode,
        };
    }

    private static bool ChooseMapNode(int index)
    {
        NMapScreen? map = NMapScreen.Instance;
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        if (map == null || !GodotObject.IsInstanceValid(map) || runState == null)
        {
            return false;
        }
        List<NMapPoint> available = SimMapHandler.AvailableNodes(map, runState);
        if (index < 0 || index >= available.Count)
        {
            return false;
        }
        NMapPoint point = available[index];
        if (!GodotObject.IsInstanceValid(point))
        {
            Logger.Log($"[SimScreenAdvice] Map node {index} is gone.");
            return false;
        }
        // Map points are briefly disabled while the screen animates in --
        // the autopilot handler waits for IsEnabled before clicking, and
        // refusing outright here made F6 look like it did nothing.
        TaskHelper.RunSafely(ClickMapPointAsync(point));
        return true;
    }

    private static async System.Threading.Tasks.Task ClickMapPointAsync(NMapPoint point)
    {
        for (int attempt = 0; attempt < 20; attempt++)
        {
            if (!GodotObject.IsInstanceValid(point))
            {
                return;
            }
            if (point.IsEnabled)
            {
                await UiHelper.Click(point);
                return;
            }
            await System.Threading.Tasks.Task.Delay(100);
        }
        Logger.Log("[SimScreenAdvice] Map node never became clickable.");
    }

    // ------------------------------------------------------------------
    // Card reward (post-combat pick)
    // ------------------------------------------------------------------

    private static SimScreenDecision? DescribeCardReward(NCardRewardSelectionScreen screen)
    {
        List<NGridCardHolder> holders = RewardHolders(screen);
        if (holders.Count == 0)
        {
            return null;
        }
        // The reward we opened is up: from here on, coming back unclaimed
        // means it was declined (see ShownCardRewards).
        if (_openedCardReward != null)
        {
            ShownCardRewards.Add(_openedCardReward);
            _openedCardReward = null;
        }

        var cards = new List<Dictionary<string, object?>>();
        var labels = new List<string>();
        for (int i = 0; i < holders.Count; ++i)
        {
            CardModel? card = holders[i].CardModel;
            Dictionary<string, object?> data = card != null
                ? SimStateExtractor.SerializeCard(card)
                : new Dictionary<string, object?>();
            data["index"] = i;
            cards.Add(data);
            labels.Add(card?.Title ?? "");
        }

        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.CardRewardState,
            ["cards"] = cards,
            ["can_skip"] = true,
        };
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.CardRewardState,
            State = state,
            OptionCount = holders.Count,
            OptionLabels = labels,
            Screen = screen,
            ScreenName = nameof(NCardRewardSelectionScreen),
            OptionNodes = holders.Select(h => (Control?)h).ToList(),
            // The Skip button itself: always the first alternative
            // (CardRewardAlternative.Generate adds Skip before any other).
            SkipNode = RewardSkipButton(screen),
            Choose = index => ChooseCardReward(screen, index),
        };
    }

    /// <summary>
    /// The offered cards, in screen order. Deliberately NOT
    /// `UiHelper.FindAll&lt;NCardHolder&gt;`: that walks the whole subtree in
    /// traversal order and also matches holders that are not offers (the
    /// reward-alternative buttons under `UI/RewardAlternatives`, previews),
    /// which shifted every index — F6 took the wrong card (2026-08-05). The
    /// screen's own accessors read the children of `_cardRow` and nothing
    /// else (NCardRewardSelectionScreen.cs:223/302/366), so we do the same.
    /// </summary>
    private static List<NGridCardHolder> RewardHolders(NCardRewardSelectionScreen screen) =>
        CardRowHolders(screen, typeof(NCardRewardSelectionScreen), fallbackScreen: screen);

    /// <summary>
    /// The `_cardRow` children of any screen that lays its offer out that way
    /// (the post-combat reward and the in-combat "choose a card" both do).
    /// </summary>
    private static List<NGridCardHolder> CardRowHolders(
        GodotObject screen, Type screenType, Node? fallbackScreen)
    {
        try
        {
            FieldInfo? field = screenType.GetField(
                "_cardRow", BindingFlags.Instance | BindingFlags.NonPublic);
            if (field?.GetValue(screen) is Node row && GodotObject.IsInstanceValid(row))
            {
                // QueueFree'd nodes stay children until the end of the frame,
                // and `SetOptions` frees the previous offer and adds the new
                // one in a single call -- read in that window, the row holds
                // both generations. Dropping the dying ones (and the
                // model-less ones, which are never a clickable offer) keeps
                // index i meaning "the i-th card the player can see".
                return row.GetChildren(false).OfType<NGridCardHolder>()
                    .Where(h => GodotObject.IsInstanceValid(h) &&
                                !h.IsQueuedForDeletion() &&
                                h.CardModel != null)
                    .ToList();
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Card row unavailable: {ex.Message}");
        }
        // Fallback: the grid holders anywhere under the screen, which at
        // least excludes the alternative buttons (they are NButtons).
        if (fallbackScreen == null || !GodotObject.IsInstanceValid(fallbackScreen))
        {
            return new List<NGridCardHolder>();
        }
        return UiHelper.FindAll<NGridCardHolder>(fallbackScreen)
            .Where(h => GodotObject.IsInstanceValid(h) && h.CardModel != null)
            .ToList();
    }

    // ------------------------------------------------------------------
    // "Choose a card" (Skill/Attack/Power potions, Discovery-style effects)
    // ------------------------------------------------------------------

    /// <summary>
    /// The in-combat card generator (`CardSelectCmd.FromChooseACardScreen`,
    /// used by SkillPotion and friends): pick 1 of 3 freshly generated cards,
    /// usually skippable.
    ///
    /// Autopilot never sees this screen at all -- with an `ICardSelector`
    /// installed, `FromChooseACardScreen` answers the callback and returns
    /// before any UI exists (CardSelectCmd.cs:228-231). In advisor mode there
    /// is no selector, so the real screen opens, and until now nothing
    /// described it: no advice, and F7 sat on it forever (2026-08-05).
    /// </summary>
    private static SimScreenDecision? DescribeChooseACard(NChooseACardSelectionScreen screen)
    {
        List<NGridCardHolder> holders =
            CardRowHolders(screen, typeof(NChooseACardSelectionScreen), fallbackScreen: screen);
        if (holders.Count == 0)
        {
            return null;
        }

        var cards = new List<Dictionary<string, object?>>();
        var labels = new List<string>();
        for (int i = 0; i < holders.Count; ++i)
        {
            CardModel card = holders[i].CardModel!;
            Dictionary<string, object?> data = SimStateExtractor.SerializeCard(card);
            data["index"] = i;
            cards.Add(data);
            labels.Add(card.Title);
        }

        bool canSkip = SkipButton(screen) != null;
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        // What opened the screen (CardSelectContextNoPrefsPatch captured it
        // on `FromChooseACardScreen`: Discovery, a Skill/Attack/Power Potion,
        // Lead Paperweight). In a fight the advisor's mirror needs it to
        // replay the opening play and stand on the same choice; without it
        // every such offer fell back from Instinct to the search's deck-pick
        // head (73 of 289 answers in one live run, 2026-11-08).
        (string? source, string? promptKey, string? sourceModel, _) = SimCardSelectContext.Peek();
        bool fromThisScreen = source == "FromChooseACardScreen";
        Dictionary<string, object> state = new()
        {
            // The card-pick head is the closest trained surface, so it rides
            // the card_reward dialect -- but flagged, because the meaning is
            // not the same: this copy is generated INTO THE FIGHT, not added
            // to the deck, so a "bad deck card" can still be the right pick.
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.CardRewardState,
            ["surface"] = "choose_a_card",
            ["cards"] = cards,
            ["can_skip"] = canSkip,
            ["combat"] = (object?)SimCombatHandler.BuildEmbeddedCombatState(me)!,
        };
        if (fromThisScreen)
        {
            state["source"] = source!;
            state["prompt_key"] = (object?)promptKey!;
            state["source_model"] = (object?)sourceModel!;
            state["source_kind"] = (object?)SimCardSelectContext.SourceKind!;
            state["source_target_index"] = (object?)SimCardSelectContext.SourceTargetIndex!;
            state["source_upgraded"] = (object?)SimCardSelectContext.SourceUpgraded!;
        }
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.CardRewardState,
            State = state,
            OptionCount = holders.Count,
            OptionLabels = labels,
            Screen = screen,
            ScreenName = nameof(NChooseACardSelectionScreen),
            OptionNodes = holders.Select(h => (Control?)h).ToList(),
            SkipNode = SkipButton(screen),
            Choose = index => ChooseGeneratedCard(screen, index),
        };
    }

    /// <summary>The skip button, or null when this choice cannot be skipped.</summary>
    private static NChoiceSelectionSkipButton? SkipButton(NChooseACardSelectionScreen screen)
    {
        try
        {
            FieldInfo? field = typeof(NChooseACardSelectionScreen).GetField(
                "_skipButton", BindingFlags.Instance | BindingFlags.NonPublic);
            // The screen hides AND disables the button when canSkip is false
            // (NChooseACardSelectionScreen.cs:322-323), so visibility is the
            // honest test for "is skipping on the table".
            if (field?.GetValue(screen) is NChoiceSelectionSkipButton button &&
                GodotObject.IsInstanceValid(button) && button.IsVisibleInTree())
            {
                return button;
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Skip button unavailable: {ex.Message}");
        }
        return null;
    }

    private static bool ChooseGeneratedCard(NChooseACardSelectionScreen screen, int index)
    {
        if (!(GodotObject.IsInstanceValid(screen) && screen.IsVisibleInTree()))
        {
            return false;
        }
        if (index < 0)
        {
            return false;
        }
        List<NGridCardHolder> holders =
            CardRowHolders(screen, typeof(NChooseACardSelectionScreen), fallbackScreen: screen);
        if (index >= holders.Count)
        {
            NChoiceSelectionSkipButton? skip = SkipButton(screen);
            if (skip == null)
            {
                Logger.Log("[SimScreenAdvice] Choose-a-card: skip recommended but not offered.");
                return false;
            }
            TaskHelper.RunSafely(UiHelper.Click(skip));
            return true;
        }
        NGridCardHolder holder = holders[index];
        holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);
        return true;
    }

    private static bool ChooseCardReward(NCardRewardSelectionScreen screen, int index)
    {
        if (!(GodotObject.IsInstanceValid(screen) && screen.IsVisibleInTree()))
        {
            return false;
        }
        List<NGridCardHolder> holders = RewardHolders(screen);
        if (index < 0)
        {
            return false;
        }
        // Past the last card == "skip the reward", the same spelling the
        // autopilot dialect uses (an out-of-range choose is a skip).
        if (index >= holders.Count)
        {
            return TrySkipCardReward(screen);
        }
        NGridCardHolder holder = holders[index];
        holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);
        return true;
    }

    /// <summary>
    /// Skip a card reward by completing the screen's private
    /// `_completionSource` with null -- the same mechanism
    /// SimCardRewardScreenHandler uses (CardReward.cs:260-267 treats a null
    /// result as end-selection-without-reward). There is no skip button to
    /// click.
    /// </summary>
    /// <summary>The reward screen's Skip button (for the highlight ring), or
    /// the alternatives row when the button cannot be found.</summary>
    private static Control? RewardSkipButton(NCardRewardSelectionScreen screen)
    {
        Control? row = screen.GetNodeOrNull<Control>("UI/RewardAlternatives");
        if (row == null)
        {
            return null;
        }
        return UiHelper.FindAll<NCardRewardAlternativeButton>(row)
            .FirstOrDefault(b => GodotObject.IsInstanceValid(b) && b.IsVisibleInTree()) ?? row;
    }

    private static bool TrySkipCardReward(NCardRewardSelectionScreen screen)
    {
        try
        {
            FieldInfo? field = typeof(NCardRewardSelectionScreen).GetField(
                "_completionSource", BindingFlags.Instance | BindingFlags.NonPublic);
            var tcs = (System.Threading.Tasks.TaskCompletionSource<int?>?)field?.GetValue(screen);
            if (tcs == null || tcs.Task.IsCompleted)
            {
                return false;
            }
            tcs.SetResult(null);
            // The reward survives the skip (see SkippedCardRewards); record
            // the decision or the loot screen will offer it straight back.
            if (_openedCardReward != null)
            {
                SkippedCardRewards.Add(_openedCardReward);
                _openedCardReward = null;
            }
            return true;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Card-reward skip failed: {ex.Message}");
            return false;
        }
    }

    // ------------------------------------------------------------------
    // Post-combat loot screen (answered locally: take it all, then proceed)
    // ------------------------------------------------------------------

    private static SimScreenDecision? DescribeRewards(NRewardsScreen screen)
    {
        List<NRewardButton> buttons = ClaimableRewards(screen);
        // Everything claimable is taken: a potion the full belt blocks is the
        // one real question left on this screen -- for an advisor that can
        // answer it (PotionSwapAdvice). Otherwise, as before, proceed past it.
        if (buttons.Count == 0)
        {
            SimScreenDecision? swap = DescribePotionSwap(screen);
            if (swap != null)
            {
                return swap;
            }
        }
        NProceedButton? proceed = UiHelper.FindFirst<NProceedButton>(screen);
        if (buttons.Count == 0 && (proceed == null || !proceed.IsEnabled))
        {
            return null;
        }

        var advice = new SimAdvice { Note = L10n.T("loot: claim everything, then proceed") };
        for (int i = 0; i < buttons.Count; i++)
        {
            advice.Options.Add(new SimAdviceOption
            {
                Label = RewardLabel(buttons[i]),
                IsBest = i == 0,
            });
        }
        advice.Options.Add(new SimAdviceOption
        {
            Label = "proceed",
            IsBest = buttons.Count == 0,
        });
        int bestIndex = buttons.Count == 0 ? buttons.Count : 0;
        advice.Best = new SimBestAction
        {
            Action = "choose",
            Index = bestIndex,
            Label = advice.Options[bestIndex].Label,
        };

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.RewardScreenState,
            OptionCount = buttons.Count + 1,
            Screen = screen,
            ScreenName = nameof(NRewardsScreen),
            Local = true,
            LocalAdvice = advice,
            Choose = index => ChooseReward(screen, index),
        };
    }

    /// <summary>A potion's display name, or its id if the loc lookup throws.</summary>
    private static string SafePotionTitle(PotionModel potion)
    {
        try
        {
            string title = potion.Title.GetFormattedText();
            return string.IsNullOrWhiteSpace(title) ? potion.Id.Entry : title;
        }
        catch (Exception)
        {
            return potion.Id.Entry;
        }
    }

    /// <summary>
    /// The first full-belt potion reward still on the loot screen, as a
    /// <c>potion_swap</c> decision (v5.2, PotionSwapAdvice): option 0 leaves
    /// it, option k+1 discards belt slot k and claims it -- the option objects
    /// of the autopilot's group on <c>reward_screen</c> (GH #1069), reindexed
    /// from 0. Null when the advisor does not advertise
    /// <c>capabilities.potion_swap</c>, or no such potion is left.
    /// </summary>
    private static SimScreenDecision? DescribePotionSwap(NRewardsScreen screen)
    {
        int capability = SimAdvisor.AdvisorPotionSwapCapability;
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        if (me == null)
        {
            return null;
        }
        List<NRewardButton> blocked = FullBeltPotionRewards(screen, me);
        if (!PotionSwapAdvice.ShouldAsk(0, blocked.Count, capability))
        {
            return null;
        }
        NRewardButton button = blocked[0];
        // Names, not ids: the label is what the player reads ("discard Fire
        // Potion") and what the takeover cross-checks `best.label` against.
        List<string?> belt = me.PotionSlots.Select(p => p == null ? null : SafePotionTitle(p)).ToList();
        List<string> labels = PotionSwapAdvice.Labels(belt);
        object? reward = button.Reward is PotionReward { Potion: not null } pr
            ? SimStateExtractor.SerializePotionSlot(pr.Potion, -1)
            : null;
        string description = "";
        try
        {
            description = button.Reward?.Description.GetFormattedText() ?? "";
        }
        catch (Exception)
        {
            // Display only.
        }
        var options = new List<Dictionary<string, object?>>();
        for (int i = 0; i < labels.Count; i++)
        {
            options.Add(new Dictionary<string, object?>
            {
                ["index"] = i,
                ["id"] = RewardLabel(button),
                ["action"] = NonCombatBridgeProtocol.PotionSwapAction,
                ["label"] = labels[i],
                ["description"] = description,
                ["enabled"] = true,
                ["reward"] = reward,
                // One group per request: the first blocked reward on screen.
                ["reward_button"] = 0,
                ["discard_slot"] = PotionSwapAdvice.DiscardSlotOf(i, belt.Count),
            });
        }
        var state = new Dictionary<string, object>
        {
            [NonCombatBridgeProtocol.TypeField] = PotionSwapAdvice.AdviceFor,
            ["options"] = options,
        };
        SimStateExtractor.ApplyEnvelope(state, runState, me);
        return new SimScreenDecision
        {
            AdviceFor = PotionSwapAdvice.AdviceFor,
            State = state,
            OptionCount = labels.Count,
            OptionLabels = labels,
            Screen = screen,
            ScreenName = nameof(NRewardsScreen) + " (potion swap)",
            // The reward and the belt: a discard by hand, or the next blocked
            // potion, is a new question on the same node.
            Signature = $"potion_swap:{System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(button.Reward)}:" +
                        string.Join(",", belt),
            Choose = index => ChoosePotionSwap(screen, button, index, belt.Count),
        };
    }

    /// <summary>Full-belt potion rewards still on the screen that we have not
    /// declined (SimPotionRules.BlockedOnlyByFullBelt: Sozu-refused ones stay
    /// hidden, no discard helps there).</summary>
    private static List<NRewardButton> FullBeltPotionRewards(NRewardsScreen screen, Player me) =>
        UiHelper.FindAll<NRewardButton>(screen)
            .Where(b => GodotObject.IsInstanceValid(b) && b.IsEnabled)
            .Where(b => b.Reward is PotionReward pr && SimPotionRules.BlockedOnlyByFullBelt(me, pr.Potion))
            .Where(b => !DeclinedSwapRewards.Contains(b.Reward!))
            .ToList();

    /// <summary>
    /// Potion rewards whose swap was declined: left on the screen and never
    /// asked again there, as the autopilot's decline does. Without it the
    /// loot screen would re-ask the same question forever instead of
    /// proceeding. Reference identity, never cleared (rewards are built fresh
    /// per screen, as for SkippedCardRewards).
    /// </summary>
    private static readonly HashSet<object> DeclinedSwapRewards = new(ReferenceEqualityComparer.Instance);

    /// <summary>
    /// Execute option <paramref name="index"/> of a potion_swap decision: a
    /// decline is remembered (the next describe moves on to proceed or the
    /// next blocked potion); a discard frees that belt slot with the game's
    /// own discard (PotionCmd.Discard, the potion popup's) and then claims the
    /// reward into it, as the autopilot's SimRewardsScreenHandler does.
    /// </summary>
    private static bool ChoosePotionSwap(NRewardsScreen screen, NRewardButton button, int index, int beltCount)
    {
        if (!GodotObject.IsInstanceValid(screen) || !GodotObject.IsInstanceValid(button) || !button.IsEnabled)
        {
            return false;
        }
        int? slot = PotionSwapAdvice.DiscardSlotOf(index, beltCount);
        if (slot == null)
        {
            if (button.Reward != null)
            {
                DeclinedSwapRewards.Add(button.Reward);
            }
            Logger.Log("[SimScreenAdvice] Potion swap: leaving the potion reward (belt full).");
            return true;
        }
        Player? me = LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState());
        if (me == null)
        {
            return false;
        }
        int discard = slot.Value;
        TaskHelper.RunSafely(SwapAsync(me, button, discard));
        return true;
    }

    private static async System.Threading.Tasks.Task SwapAsync(Player me, NRewardButton button, int slot)
    {
        Logger.Log($"[SimScreenAdvice] Potion swap: discarding belt slot {slot} to take the reward.");
        await SimCombatHandler.DiscardPotionAndWaitAsync(me, slot, CancellationToken.None);
        if (GodotObject.IsInstanceValid(button) && button.IsEnabled)
        {
            await UiHelper.Click(button);
        }
    }

    /// <summary>
    /// Card rewards whose screen we opened and then skipped.
    ///
    /// Skipping a card reward does NOT retire it, by design: the game's Skip
    /// button is `EndSelectionAndDoNotCompleteReward`, documented as "end card
    /// selection, but don't complete it -- the player may re-enter card
    /// selection" (PostAlternateCardRewardAction). `CardReward.OnSelect` duly
    /// returns false and the loot screen re-enables the button.
    ///
    /// A human sees an offer they already declined. Autoplay saw an unclaimed
    /// reward, claimed it, skipped it, claimed it -- forever, at two decisions
    /// a second, with the run frozen on floor 5 (2026-08-06). Note the two
    /// choices ALTERNATE, so "the same choice repeated" never catches this.
    /// Remembering the decision is the fix: we declined that reward, so the
    /// only move left on the loot screen is Proceed.
    ///
    /// Reference identity, and never cleared: rewards are freshly constructed
    /// per fight, so a stale entry can never match a later one.
    /// </summary>
    private static readonly HashSet<object> SkippedCardRewards = new(ReferenceEqualityComparer.Instance);

    /// <summary>
    /// Card rewards we opened whose screen then actually came up. One still
    /// on the loot screen afterwards was declined, whoever declined it: the
    /// player skipping it by hand leaves no trace in SkippedCardRewards, and
    /// autobattle (Autobattle.cs) -- which claims the loot itself but hands
    /// the card pick to the player -- would otherwise open it straight back,
    /// forever. A click the game dropped never shows the screen, so it is
    /// still retried. Same identity rules as SkippedCardRewards.
    /// </summary>
    private static readonly HashSet<object> ShownCardRewards = new(ReferenceEqualityComparer.Instance);

    /// <summary>The card reward whose screen we most recently opened, so a
    /// skip on that screen can be attributed back to it.</summary>
    private static object? _openedCardReward;

    /// <summary>True when the player already opened and declined this card reward on the live UI.</summary>
    internal static bool IsDeclinedCardReward(Reward reward) =>
        SkippedCardRewards.Contains(reward) || ShownCardRewards.Contains(reward);

    /// <summary>
    /// Live index of <paramref name="target"/> inside <see cref="ClaimableRewards"/>, matching the exact
    /// list <see cref="ChooseReward"/> clicks. Prevents stale <c>RewardsSet.Rewards</c> indices from
    /// overshooting onto the Proceed button after another reward has already been claimed.
    /// </summary>
    internal static int? FindRewardButtonIndex(NRewardsScreen screen, Reward target)
    {
        if (!GodotObject.IsInstanceValid(screen))
        {
            return null;
        }
        List<NRewardButton> buttons = ClaimableRewards(screen);
        for (int i = 0; i < buttons.Count; i++)
        {
            if (ReferenceEquals(buttons[i].Reward, target))
            {
                return i;
            }
        }
        return null;
    }

    /// <summary>
    /// Reward buttons that can be claimed right now: live and enabled,
    /// potions only when the player can take them (free slot, no Sozu), and
    /// never a card reward we already opened and skipped.
    /// </summary>
    private static List<NRewardButton> ClaimableRewards(NRewardsScreen screen)
    {
        Player? me = LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState());
        return UiHelper.FindAll<NRewardButton>(screen)
            .Where(b => GodotObject.IsInstanceValid(b) && b.IsEnabled)
            .Where(b => b.Reward is not PotionReward pr || (me != null && SimPotionRules.CanProcure(me, pr.Potion)))
            .Where(b => b.Reward == null || !(SkippedCardRewards.Contains(b.Reward) || ShownCardRewards.Contains(b.Reward)))
            .ToList();
    }

    /// <summary>Advisor-facing label (note "gold: N" with a space; not the wire id).</summary>
    private static string RewardLabel(NRewardButton button)
    {
        try
        {
            return button.Reward switch
            {
                null => "unknown",
                GoldReward gold => $"gold: {gold.Amount}",
                Reward reward => reward.GetType().Name,
            };
        }
        catch (Exception)
        {
            return "unknown";
        }
    }

    private static bool ChooseReward(NRewardsScreen screen, int index)
    {
        if (!GodotObject.IsInstanceValid(screen))
        {
            return false;
        }
        List<NRewardButton> buttons = ClaimableRewards(screen);
        if (index >= 0 && index < buttons.Count)
        {
            // Remember which card reward this opens, so that if its screen is
            // skipped we know not to offer the button again.
            _openedCardReward = buttons[index].Reward is CardReward card ? card : null;
            TaskHelper.RunSafely(UiHelper.Click(buttons[index]));
            return true;
        }
        NProceedButton? proceed = UiHelper.FindFirst<NProceedButton>(screen);
        if (proceed == null || !GodotObject.IsInstanceValid(proceed) || !proceed.IsEnabled)
        {
            return false;
        }
        TaskHelper.RunSafely(UiHelper.Click(proceed));
        return true;
    }

    // ------------------------------------------------------------------
    // Card select (Armaments, rest-site smith, transform, enchant, grants)
    // ------------------------------------------------------------------

    /// <summary>
    /// How many cards this screen already has selected, or -1 when the screen
    /// does not keep a `_selectedCards` set we recognise.
    ///
    /// Every deck-select screen in v0.107.1 spells it the same way
    /// (NSimpleCardSelectScreen, NDeckCardSelectScreen, NDeckUpgradeSelect-
    /// Screen, NDeckEnchantSelectScreen, NDeckTransformSelectScreen,
    /// NCombatPileCardSelectScreen), and it is the only honest way to tell
    /// "nothing picked yet" from "picked, waiting to be confirmed" -- an
    /// enabled Confirm button does NOT mean a pick has happened
    /// (NSimpleCardSelectScreen._Ready enables it up front whenever
    /// MinSelect == 0).
    /// </summary>
    private static int SelectedCount(NCardGridSelectionScreen screen)
        => SelectedCards(screen)?.Count ?? -1;

    /// <summary>
    /// The cards this screen already has selected, or null when the screen
    /// does not keep a `_selectedCards` set we recognise. See
    /// <see cref="SelectedCount" /> for why this field is the honest source.
    ///
    /// The identities matter, not just the count: `_selectedCards` is a
    /// HashSet, so clicking an already-selected card **de-selects** it
    /// (NDeckCardSelectScreen.cs:262). Offering a picked card again is
    /// therefore a way to loop forever on a screen that needs two cards.
    /// </summary>
    private static HashSet<CardModel>? SelectedCards(NCardGridSelectionScreen screen)
    {
        try
        {
            FieldInfo? field = screen.GetType().GetField(
                "_selectedCards", BindingFlags.Instance | BindingFlags.NonPublic);
            // HashSet&lt;T&gt; does not implement the non-generic ICollection,
            // so walk it the one way that works for any set or list shape.
            if (field?.GetValue(screen) is System.Collections.IEnumerable selected)
            {
                var cards = new HashSet<CardModel>();
                foreach (object? item in selected)
                {
                    if (item is CardModel card)
                    {
                        cards.Add(card);
                    }
                }
                return cards;
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Selection count unavailable: {ex.Message}");
        }
        return null;
    }

    /// <summary>
    /// The holders this screen will still accept a pick on: everything on the
    /// grid minus what is already selected. Both the description and the click
    /// go through here so an index means the same thing on both sides.
    /// </summary>
    private static List<NGridCardHolder> SelectableHolders(NCardGridSelectionScreen screen)
    {
        NCardGrid? grid = UiHelper.FindFirst<NCardGrid>(screen);
        if (grid == null || !GodotObject.IsInstanceValid(grid))
        {
            return new List<NGridCardHolder>();
        }
        HashSet<CardModel>? selected = SelectedCards(screen);
        return grid.CurrentlyDisplayedCardHolders
            .Where(h => GodotObject.IsInstanceValid(h) && h.CardModel != null)
            .Where(h => selected == null || !selected.Contains(h.CardModel!))
            .ToList();
    }

    /// <summary>
    /// The confirm button this screen is currently waiting on, or null.
    ///
    /// These screens do NOT share one confirm button, and that is what made
    /// F7 stall on every smith and every enchant and let the shop's card
    /// removal collect a growing pile of Strikes (reported 2026-08-06):
    ///
    ///   NSimpleCardSelectScreen    %Confirm completes the selection.
    ///   NDeckCardSelectScreen      %Confirm only OPENS a preview; the
    ///     / NDeckTransformSelect   selection is completed by the preview
    ///                              container's own confirm -- and with
    ///                              MinSelect == MaxSelect (a shop purge)
    ///                              %Confirm never enables at ALL, because
    ///                              picking the last card opens the preview
    ///                              directly (OnCardClicked -> PreviewSelection).
    ///   NDeckUpgradeSelectScreen   no main confirm; clicking a card shows
    ///                              %Upgrade{Single,Multi}PreviewContainer
    ///                              whose child `Confirm` completes it.
    ///   NDeckEnchantSelectScreen   `Confirm` (NOT `%Confirm`), then
    ///                              %Enchant{Single,Multi}PreviewContainer/Confirm.
    ///
    /// Looking only for `%Confirm` therefore found a disabled button, or no
    /// button, on three of the four -- so the pick was never committed, the
    /// screen stayed open, and the next poll picked another card. Ask instead
    /// for "an enabled, visible confirm anywhere on this screen", preferring
    /// one inside a preview container: while a preview is up the main confirm
    /// can still be live, and re-pressing it just re-opens the preview.
    /// </summary>
    private static NConfirmButton? PendingConfirm(NCardGridSelectionScreen screen)
    {
        List<NConfirmButton> buttons = UiHelper.FindAll<NConfirmButton>(screen)
            .Where(b => GodotObject.IsInstanceValid(b) && b.IsEnabled && b.IsVisibleInTree())
            .ToList();
        if (buttons.Count == 0)
        {
            return null;
        }
        foreach (NConfirmButton button in buttons)
        {
            if (IsUnderPreviewContainer(button, screen))
            {
                return button;
            }
        }
        return buttons[0];
    }

    /// <summary>Is this button inside one of the screen's preview panels?</summary>
    private static bool IsUnderPreviewContainer(Node node, Node screen)
    {
        for (Node? walk = node; walk != null && walk != screen; walk = walk.GetParent())
        {
            if (walk.Name.ToString().Contains("Preview", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// The HAND is asking, and nothing is on the overlay stack.
    ///
    /// `CardSelectCmd.FromHand` does not open a screen -- it puts the hand
    /// itself into a selection mode (`NCombatRoom.Ui.Hand.SelectCards`,
    /// CardSelectCmd.cs:727) where you click cards in hand and press a
    /// checkmark. Everything this describer knew about lived on the overlay
    /// stack or was a room, so an in-hand selection was invisible to it:
    /// `Describe()` returned null, `ScheduleAdvice` fell through to the combat
    /// board, and every card it then tried to play was silently dropped by the
    /// action queue -- which is blocked precisely because a selection is
    /// pending. The result was a livelock, not a stall: 2,795 `Defend`s in
    /// 2h40m on floor 3 of act 2 (Ashwater potion, "choose any number of cards
    /// to exhaust", 2026-08-06), with the action counter ticking up the whole
    /// time so every watchdog read it as healthy.
    ///
    /// This is a large class of effects, not one potion: Burning Pact, Brand,
    /// Scavenge, True Grit, Tyranny, every discard-selection, and the in-hand
    /// upgrade mode all come through here.
    /// </summary>
    private static SimScreenDecision? DescribeHandSelect()
    {
        NPlayerHand? hand = NPlayerHand.Instance;
        if (hand == null || !GodotObject.IsInstanceValid(hand))
        {
            return null;
        }
        NPlayerHand.Mode mode = hand.CurrentMode;
        if (mode != NPlayerHand.Mode.SimpleSelect && mode != NPlayerHand.Mode.UpgradeSelect)
        {
            return null;
        }

        (int minSelect, int maxSelect) = ReadHandSelectionBounds(hand);
        int selected = HandSelectedCount(hand);
        NConfirmButton? confirm = HandConfirmButton(hand);

        // A picked card LEAVES the hand (SelectCardInSimpleMode ->
        // RemoveCardHolder, into the selected-card container), so unlike the
        // grid screens there is nothing to filter out here: what is still in
        // hand is exactly what is still pickable. `ActiveHolders` is already
        // restricted to the visible ones, which is how the selection filter
        // expresses "this card does not qualify".
        List<NHandCardHolder> holders = hand.ActiveHolders
            .Where(h => GodotObject.IsInstanceValid(h) && h.CardNode?.Model != null)
            .ToList();

        // The confirm button IS the game's answer to "is this selection
        // legal yet" -- RefreshSelectModeConfirmButton enables it exactly when
        // MinSelect <= count <= MaxSelect (NPlayerHand.cs). So once it is live
        // and something is picked, committing is the decision -- unless the
        // selection may still take more (Gambler's Brew, Ashwater: any
        // number), where the advisor is asked again and continues its set or
        // answers confirm (CardSelectRules.HandOffersMorePicks, GH #1770).
        bool canConfirm = selected > 0 && confirm != null &&
            GodotObject.IsInstanceValid(confirm) && confirm.IsEnabled;
        if (canConfirm && !CardSelectRules.HandOffersMorePicks(selected, maxSelect, holders.Count))
        {
            string label = selected == 1 ? "confirm" : $"confirm ({selected} cards)";
            return LocalDecision(
                NonCombatBridgeProtocol.CardSelectState, hand, "NPlayerHand",
                selected == 1 ? L10n.T("hand select: confirm") : L10n.F("hand select: confirm ({0} cards)", selected), label,
                _ =>
                {
                    if (!GodotObject.IsInstanceValid(confirm) || !confirm.IsEnabled)
                    {
                        return false;
                    }
                    TaskHelper.RunSafely(UiHelper.Click(confirm));
                    return true;
                },
                signature: $"handselect:confirm:{selected}");
        }

        if (holders.Count == 0)
        {
            return null;
        }

        var cards = new List<Dictionary<string, object?>>();
        var labels = new List<string>();
        for (int i = 0; i < holders.Count; ++i)
        {
            Dictionary<string, object?> data =
                SimStateExtractor.SerializeCard(holders[i].CardNode!.Model);
            data["index"] = i;
            cards.Add(data);
            labels.Add(holders[i].CardNode!.Model.Title);
        }

        (string? source, string? promptKey, string? sourceModel, bool? cancelable) =
            SimCardSelectContext.Peek();

        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.CardSelectState,
            ["cards"] = cards,
            ["min_select"] = minSelect,
            ["max_select"] = maxSelect,
            ["min_count"] = minSelect,
            ["max_count"] = maxSelect,
            ["cancelable"] = cancelable ?? (minSelect <= 0),
            ["prompt_key"] = (object?)promptKey!,
            ["source"] = (object?)source!,
            ["source_model"] = (object?)sourceModel!,
            // The source model'"'"'s own detail: its KIND by runtime type (so a
            // client never has to infer "is this a card?" from whether the id
            // turns up in a pile), its target while the play is still in
            // flight, and whether the copy played was upgraded. See
            // SimCardSelectContext.SourceKind / SourceTargetIndex.
            ["source_kind"] = (object?)SimCardSelectContext.SourceKind!,
            ["source_target_index"] = (object?)SimCardSelectContext.SourceTargetIndex!,
            ["source_upgraded"] = (object?)SimCardSelectContext.SourceUpgraded!,
            ["screen"] = "NPlayerHand",
            ["combat"] = (object?)SimCombatHandler.BuildEmbeddedCombatState(me)!,
        };
        if (canConfirm)
        {
            // Cards already taken, sent once the selection may stop here
            // (GH #1770): the advisor continues its planned set, or answers
            // skip, which confirms what is taken (ConfirmHandSelection).
            // Before the minimum is met no confirm exists to answer with,
            // so the advisor is asked as before.
            state["selected_count"] = selected;
        }
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.CardSelectState,
            State = state,
            OptionCount = holders.Count,
            OptionLabels = labels,
            Screen = hand,
            ScreenName = "NPlayerHand",
            // `index == OptionCount` is the takeover's SKIP leg (SimAdvisor).
            Choose = index =>
                index >= holders.Count
                    ? ConfirmHandSelection(hand)
                    : ChooseHandCard(hand, index),
        };
    }

    /// <summary>
    /// Commit the hand selection AS IT STANDS -- the takeover's `skip` leg.
    ///
    /// <para>A hand select has no skip option to click: "select nothing" here
    /// means pressing CONFIRM with an empty selection. The takeover expresses a
    /// skip as `index == OptionCount` (SimAdvisor), a phantom option one past
    /// the end that every grid screen answers with its skip button -- and this
    /// screen could not answer at all: `could not pick option 1 on
    /// NPlayerHand`, then 180s of nothing until the stall guard killed the
    /// run.</para>
    ///
    /// <para>Unreachable until the advisor started SEARCHING end-of-turn
    /// retain screens. Well-Laid Plans offers `min_select` 0, so a search that
    /// decides to retain nothing answers with a skip -- which no in-combat
    /// selection had ever produced before (zero occurrences of `0 pick(s)
    /// searched` across the check10 and check11 batches, two in the first run
    /// after).</para>
    ///
    /// <para>`IsEnabled` is the game's own legality test --
    /// `RefreshSelectModeConfirmButton` enables the button exactly when
    /// MinSelect &lt;= count &lt;= MaxSelect (NPlayerHand.cs) -- so it needs no
    /// second opinion here. A skip the game considers illegal simply fails,
    /// and the takeover re-asks.</para>
    /// </summary>
    private static bool ConfirmHandSelection(NPlayerHand hand)
    {
        NConfirmButton? confirm = HandConfirmButton(hand);
        if (confirm == null || !GodotObject.IsInstanceValid(confirm) || !confirm.IsEnabled)
        {
            return false;
        }
        TaskHelper.RunSafely(UiHelper.Click(confirm));
        return true;
    }

    /// <summary>
    /// Pick a card in hand while the hand is in a selection mode.
    ///
    /// NOT `UiHelper.Click(holder.Hitbox)`: that emits the hitbox's `Released`
    /// signal, and a card holder does not listen to it. It listens to
    /// `MousePressed`/`MouseReleased` and to real input in `_GuiInput`, both of
    /// which end in `EmitPressed` -> the holder's own `Pressed` signal, which
    /// is what `NPlayerHand.OnHolderPressed` is connected to. Clicking the
    /// hitbox therefore SUCCEEDED and selected nothing -- three identical
    /// picks in a row until the runaway guard stopped autoplay. So emit the
    /// signal the holder actually publishes.
    /// </summary>
    private static bool ChooseHandCard(NPlayerHand hand, int index)
    {
        if (!GodotObject.IsInstanceValid(hand))
        {
            return false;
        }
        // Re-read the hand: the description was computed against a list that
        // may have moved (a card selected, a monster's power revalidating the
        // filter), and an index is only as good as the list it came from.
        List<NHandCardHolder> holders = hand.ActiveHolders
            .Where(h => GodotObject.IsInstanceValid(h) && h.CardNode?.Model != null)
            .ToList();
        if (index < 0 || index >= holders.Count)
        {
            return false;
        }
        NHandCardHolder holder = holders[index];
        // Read before the press: a press that lands frees the holder's card.
        string title = holder.CardNode!.Model.Title;
        int before = HandSelectedCount(hand);
        holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);
        // Report what the game did, not what we asked for. A pick that does
        // not land is indistinguishable from one that does at this level, and
        // that is precisely how the hitbox version stayed invisible.
        if (HandPickLanded(hand, holder, before))
        {
            return true;
        }
        Logger.Log(
            $"[SimScreenAdvice] Hand pick '{title}' did not change the selection " +
            $"({before} selected; {HandPressRefusal(hand)}).");
        return false;
    }

    /// <summary>
    /// Did the press take the card? The selection grew, or the press finished
    /// the selection outright: the hand left its select mode, or the card left
    /// the hand. The last two are how a pick that also CONFIRMS looks
    /// (GH #1413): BetterSpire2's AutoConfirmSingleCard completes a one-card
    /// selection inside the press, so the selection is already cleared when
    /// it is counted, and a landed pick read as refused.
    /// </summary>
    private static bool HandPickLanded(NPlayerHand hand, NHandCardHolder holder, int before)
    {
        if (HandSelectedCount(hand) != before)
        {
            return true;
        }
        if (hand.CurrentMode != NPlayerHand.Mode.SimpleSelect &&
            hand.CurrentMode != NPlayerHand.Mode.UpgradeSelect)
        {
            return true;
        }
        return !GodotObject.IsInstanceValid(holder) || !holder.IsInsideTree() || holder.CardNode == null;
    }

    /// <summary>
    /// Why a press changed nothing, so a refused pick says why (GH #1413: one
    /// did not, and its log could not tell the cases apart).
    /// `NPlayerHand.OnHolderPressed` drops a press when peeking, outside a
    /// combat in progress, or under an overlay. Another mod's patch on the
    /// selection can drop one too: BetterSpire2's AutoConfirmSingleCard
    /// ignores the first press after a selection prompt opens ("blocking
    /// phantom selection"), and that press is what wedged the run.
    /// </summary>
    private static string HandPressRefusal(NPlayerHand hand)
    {
        try
        {
            var reasons = new List<string>();
            if (hand.PeekButton?.IsPeeking == true)
                reasons.Add("peeking");
            if (!SimChoiceCapture.SafeInCombat())
                reasons.Add("combat not in progress");
            int overlays = NOverlayStack.Instance?.ScreenCount ?? 0;
            if (overlays > 0)
                reasons.Add($"{overlays} overlay(s) up: {NOverlayStack.Instance!.Peek()?.GetType().Name}");
            string patchers = ForeignHandSelectPatchers();
            if (patchers.Length > 0)
                reasons.Add($"selection patched by {patchers}");
            return reasons.Count > 0 ? string.Join(", ", reasons) : "no known cause";
        }
        catch (Exception ex)
        {
            return $"cause unreadable: {ex.Message}";
        }
    }

    /// <summary>The Harmony owners, other than this mod, patching the hand's
    /// press-to-select path; empty when there are none.</summary>
    private static string ForeignHandSelectPatchers()
    {
        var owners = new SortedSet<string>(StringComparer.Ordinal);
        foreach (string name in new[] { "OnHolderPressed", "SelectCardInSimpleMode", "SelectCardInUpgradeMode", "SelectCards" })
        {
            MethodInfo? method = HarmonyLib.AccessTools.Method(typeof(NPlayerHand), name);
            HarmonyLib.Patches? info = method == null ? null : HarmonyLib.Harmony.GetPatchInfo(method);
            if (info == null)
            {
                continue;
            }
            foreach (string owner in info.Owners)
            {
                if (owner != MainFile.ModId)
                {
                    owners.Add(owner);
                }
            }
        }
        return string.Join(", ", owners);
    }

    /// <summary>The hand's `%SelectModeConfirmButton` -- the checkmark.</summary>
    private static NConfirmButton? HandConfirmButton(NPlayerHand hand)
    {
        try
        {
            return hand.GetNodeOrNull<NConfirmButton>("%SelectModeConfirmButton")
                ?? UiHelper.FindFirst<NConfirmButton>(hand);
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Hand confirm unavailable: {ex.Message}");
            return null;
        }
    }

    /// <summary>How many cards the hand's selection already holds.</summary>
    private static int HandSelectedCount(NPlayerHand hand)
    {
        try
        {
            FieldInfo? field = typeof(NPlayerHand).GetField(
                "_selectedCards", BindingFlags.Instance | BindingFlags.NonPublic);
            if (field?.GetValue(hand) is System.Collections.IEnumerable selected)
            {
                int count = 0;
                foreach (object? _ in selected)
                {
                    count++;
                }
                return count;
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Hand selection count unavailable: {ex.Message}");
        }
        return 0;
    }

    /// <summary>
    /// The hand's active `CardSelectorPrefs` bounds. Falls back to (1, 1) --
    /// the shape of nearly every in-hand selection -- but note the fallback is
    /// only ever a description detail here: what may be committed is decided by
    /// the game's own confirm button, not by these numbers.
    /// </summary>
    private static (int, int) ReadHandSelectionBounds(NPlayerHand hand)
    {
        try
        {
            FieldInfo? field = typeof(NPlayerHand).GetField(
                "_prefs", BindingFlags.Instance | BindingFlags.NonPublic);
            if (field?.GetValue(hand) is CardSelectorPrefs prefs)
            {
                return (prefs.MinSelect, prefs.MaxSelect);
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Hand selection bounds unavailable: {ex.Message}");
        }
        return (1, 1);
    }

    /// <summary><c>NDeckEnchantSelectScreen._enchantment</c>, set by
    /// <c>ShowScreen</c> (the same field name in v0.107.1 through v0.113.1);
    /// null if a build renames it.</summary>
    private static readonly FieldInfo? DeckEnchantField =
        typeof(NDeckEnchantSelectScreen).GetField(
            "_enchantment", BindingFlags.Instance | BindingFlags.NonPublic);

    /// <summary>
    /// The enchantment an enchant grid will stamp, as its <c>Id.Entry</c>
    /// (GH #574), or null when <paramref name="screen"/> is not an enchant
    /// select. Read off the screen itself (<see cref="DeckEnchantField"/>).
    /// If that field cannot be read, the fallback is the
    /// <c>FromDeckForEnchantment</c> capture, which that entry point's
    /// prefix rewrites first thing on every call, so it names this screen's
    /// enchantment unless the prefix itself was skipped.
    /// </summary>
    private static string? PendingEnchantmentOf(NCardGridSelectionScreen screen)
    {
        if (screen is not NDeckEnchantSelectScreen)
        {
            return null;
        }
        try
        {
            if (DeckEnchantField?.GetValue(screen) is EnchantmentModel enchantment)
            {
                return SimCardSelectContext.EntryOf(enchantment);
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Enchant screen's enchantment unavailable: {ex.Message}");
        }
        return SimCardSelectContext.PendingEnchantment;
    }

    private static SimScreenDecision? DescribeCardSelect(NCardGridSelectionScreen screen)
    {
        // Once something is selected, the question is no longer "which card" --
        // it is "commit this". Describing the grid again here is what let
        // autoplay pick a second, third, ... card on a screen that was only
        // ever waiting to be confirmed (59 straight `Takeover executed on
        // NDeckEnchantSelectScreen: Defend` in godot.log, 2026-08-06).
        // Except an "up to N" combat pile pick (Neow's Fury), which keeps
        // offering the rest: see CardGridRules.OffersMorePicks.
        int selected = SelectedCount(screen);
        (int minSelect, int maxSelect) = ReadSelectionBounds(screen);
        // Already-selected cards are excluded: `_selectedCards` is a HashSet,
        // so re-picking one DE-selects it, and an autoplay loop that keeps
        // being offered its own last pick can toggle a card on and off forever.
        List<NGridCardHolder> holders = SelectableHolders(screen);
        if (!CardGridRules.OffersMorePicks(screen.GetType().Name, selected, maxSelect, holders.Count))
        {
            NConfirmButton? confirm = PendingConfirm(screen);
            if (confirm != null)
            {
                string label = selected == 1 ? "confirm" : $"confirm ({selected} cards)";
                return LocalDecision(
                    NonCombatBridgeProtocol.CardSelectState, screen, screen.GetType().Name,
                    selected == 1 ? L10n.T("card select: confirm") : L10n.F("card select: confirm ({0} cards)", selected), label,
                    _ =>
                    {
                        if (!GodotObject.IsInstanceValid(confirm) || !confirm.IsEnabled)
                        {
                            return false;
                        }
                        TaskHelper.RunSafely(UiHelper.Click(confirm));
                        return true;
                    });
            }
            if (selected >= maxSelect)
            {
                // Picked everything it asked for, but nothing to press yet:
                // the preview is still animating in. A wait, not a decision.
                return null;
            }
            // Otherwise this screen is not waiting to be confirmed, it is
            // waiting for the REST of the selection. A screen with
            // MinSelect == MaxSelect never enables a confirm at ALL
            // (RefreshConfirmButtonVisibility gates on MinSelect != MaxSelect,
            // NDeckCardSelectScreen.cs:241) and opens its own preview once the
            // last card is picked -- so on the Amalgamator's "combine two
            // Strikes" the branch above found no button, this describer
            // returned null, and the screen dropped out of the decision stream
            // entirely: a permanent stall on floor 21, 2026-08-06. Fall
            // through and offer what is still pickable.
        }

        if (holders.Count == 0)
        {
            return null;
        }

        var cards = new List<Dictionary<string, object?>>();
        var labels = new List<string>();
        for (int i = 0; i < holders.Count; ++i)
        {
            Dictionary<string, object?> data = SimStateExtractor.SerializeCard(holders[i].CardModel!);
            data["index"] = i;
            cards.Add(data);
            labels.Add(holders[i].CardModel!.Title);
        }

        // The prompt key is the authoritative "what does picking this MEAN"
        // signal (TO_UPGRADE / TO_REMOVE / TO_TRANSFORM ...) and the Python
        // side keys its policy surface off it. CardSelectContextPatch records
        // it for every CardSelectCmd entry point, including the ones that
        // never reach ICardSelector -- which is all of them in advisor mode --
        // so PEEK it here rather than consuming it.
        (string? source, string? promptKey, string? sourceModel, bool? cancelable) =
            SimCardSelectContext.Peek();

        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        Player? me = LocalContext.GetMe(runState);
        Dictionary<string, object> state = new()
        {
            [NonCombatBridgeProtocol.TypeField] = NonCombatBridgeProtocol.CardSelectState,
            ["cards"] = cards,
            ["min_select"] = minSelect,
            ["max_select"] = maxSelect,
            ["min_count"] = minSelect,
            ["max_count"] = maxSelect,
            ["cancelable"] = cancelable ?? (minSelect <= 0),
            ["prompt_key"] = (object?)promptKey!,
            ["source"] = (object?)source!,
            ["source_model"] = (object?)sourceModel!,
            // The source model'"'"'s own detail: its KIND by runtime type (so a
            // client never has to infer "is this a card?" from whether the id
            // turns up in a pile), its target while the play is still in
            // flight, and whether the copy played was upgraded. See
            // SimCardSelectContext.SourceKind / SourceTargetIndex.
            ["source_kind"] = (object?)SimCardSelectContext.SourceKind!,
            ["source_target_index"] = (object?)SimCardSelectContext.SourceTargetIndex!,
            ["source_upgraded"] = (object?)SimCardSelectContext.SourceUpgraded!,
            ["screen"] = screen.GetType().Name,
            // Which enchantment a TO_ENCHANT pick stamps (GH #574); null on
            // every other grid.
            ["pending_enchantment"] = (object?)PendingEnchantmentOf(screen)!,
            // Cards already taken on this screen (an "up to N" combat pile
            // pick asks again after each one): the advisor continues its
            // planned picks, or confirms.
            ["selected_count"] = Math.Max(0, selected),
            ["combat"] = (object?)SimCombatHandler.BuildEmbeddedCombatState(me)!,
        };
        SimStateExtractor.ApplyEnvelope(state, runState, me);

        return new SimScreenDecision
        {
            AdviceFor = NonCombatBridgeProtocol.CardSelectState,
            State = state,
            OptionCount = holders.Count,
            OptionLabels = labels,
            Screen = screen,
            ScreenName = screen.GetType().Name,
            OptionRefs = holders.Select(h => (object?)h.CardModel).ToList(),
            OptionNodes = holders.Select(h => (Control?)h).ToList(),
            // `index == OptionCount` is the takeover's SKIP leg (SimAdvisor).
            Choose = index =>
                index >= holders.Count
                    ? ConfirmGridSelection(screen)
                    : ChooseGridCard(screen, index),
        };
    }

    /// <summary>
    /// Commit the grid selection AS IT STANDS -- the takeover's `skip` leg.
    ///
    /// <para>"Choose UP TO 2 cards" is `min_select` 0, so a search may
    /// legitimately answer "take none", and the takeover expresses that as
    /// `index == OptionCount` (SimAdvisor) -- a phantom option one past the
    /// end. `ChooseGridCard` returns false for it, so the screen could not be
    /// answered at all: `could not pick option 1 on
    /// NCombatPileCardSelectScreen` with one card offered, then 180s until
    /// the stall guard killed run 005-silent-a8-0825-1344.</para>
    ///
    /// <para>The hand select grew the same leg one commit earlier
    /// (4a6838907) and this is the identical defect on the OTHER screen
    /// family -- unreachable until the advisor started searching
    /// `min_select` 0 selections, so fixing one screen only moved the stall.
    /// </para>
    ///
    /// <para><see cref="PendingConfirm"/> already carries the part that is
    /// actually hard here: these screens do not share one confirm button, and
    /// looking only for `%Confirm` finds a disabled button or none at all on
    /// three of the four topologies (see its remarks). It also filters to
    /// enabled+visible, which is the game's own legality test, so a skip the
    /// game considers illegal simply fails and the takeover re-asks.</para>
    /// </summary>
    private static bool ConfirmGridSelection(NCardGridSelectionScreen screen)
    {
        if (!(GodotObject.IsInstanceValid(screen) && screen.IsVisibleInTree()))
        {
            return false;
        }
        NConfirmButton? confirm = PendingConfirm(screen);
        if (confirm == null)
        {
            return false;
        }
        TaskHelper.RunSafely(UiHelper.Click(confirm));
        return true;
    }

    private static bool ChooseGridCard(NCardGridSelectionScreen screen, int index)
    {
        if (!(GodotObject.IsInstanceValid(screen) && screen.IsVisibleInTree()))
        {
            return false;
        }
        NCardGrid? grid = UiHelper.FindFirst<NCardGrid>(screen);
        if (grid == null || !GodotObject.IsInstanceValid(grid))
        {
            return false;
        }
        // Same filter the description used -- an index is only as good as the
        // list it was computed against.
        List<NGridCardHolder> holders = SelectableHolders(screen);
        if (index < 0 || index >= holders.Count)
        {
            return false;
        }

        grid.EmitSignal(NCardGrid.SignalName.HolderPressed, holders[index]);

        // Screens that require manual confirmation stay open until a confirm
        // button is pressed; the ones that don't close themselves on the pick.
        // Confirming is normally the NEXT decision -- DescribeCardSelect sees
        // the selection and offers it -- which keeps exactly one code path
        // pressing the button. That relies on being able to read the screen's
        // selection, so screens whose `_selectedCards` we cannot see (a future
        // shape) fall back to settling the pick here instead of stalling.
        if (SelectedCount(screen) < 0)
        {
            TaskHelper.RunSafely(ConfirmUnknownScreenAsync(screen));
        }
        return true;
    }

    /// <summary>
    /// Last-resort confirm for a card grid whose selection state we cannot
    /// read. Presses whatever confirm the screen offers, waiting for the pick
    /// (and any preview it opens) to settle. Bounded, because an unbounded
    /// retry on a screen that will not close is how this bug started.
    /// </summary>
    private static async System.Threading.Tasks.Task ConfirmUnknownScreenAsync(
        NCardGridSelectionScreen screen)
    {
        for (int attempt = 0; attempt < 6; attempt++)
        {
            // The game's own handlers use the same 200-300 ms beat before
            // reading IsEnabled.
            await System.Threading.Tasks.Task.Delay(300);
            if (!(GodotObject.IsInstanceValid(screen) && screen.IsVisibleInTree()))
            {
                return;
            }
            NConfirmButton? confirm = PendingConfirm(screen);
            if (confirm != null)
            {
                await UiHelper.Click(confirm);
            }
        }
    }

    /// <summary>
    /// (min, max) selection counts. `CardSelectorPrefs` lives in a private
    /// field on the concrete screen (`_prefs`), so this is reflection with a
    /// single-pick default -- a wrong guess only mislabels the request, it
    /// cannot mis-click.
    /// </summary>
    private static (int, int) ReadSelectionBounds(NCardGridSelectionScreen screen)
    {
        try
        {
            FieldInfo? field = screen.GetType().GetField(
                "_prefs", BindingFlags.Instance | BindingFlags.NonPublic);
            if (field?.GetValue(screen) is CardSelectorPrefs prefs)
            {
                return (prefs.MinSelect, prefs.MaxSelect);
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimScreenAdvice] Selection bounds unavailable: {ex.Message}");
        }
        return (1, 1);
    }
}
