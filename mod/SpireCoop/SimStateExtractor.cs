// SimStateExtractor.cs -- shared, full-fidelity state extraction helpers.
//
// New file, not present in the donor. Phase 1a of the bridge plan: every
// outbound decision message previously hand-rolled its own subset of card/
// creature/relic/potion/run fields (see phase1-current.md's audit, section
// 3, "Serialization helpers -- inventory of duplication/inconsistency").
// This file centralizes that into one set of static, JSON-serializable
// extractors so every handler emits the same rich schema instead of N
// slightly-different ones.
//
// Design constraints (see docs/plans/2026-07-10-real-game-bridge.md phase 1a):
//   - "C# stays dumb": raw extraction only, no auto-resolution/decision logic.
//   - Direct typed member access preferred over reflection everywhere --
//     every field this file reads turned out to be public at v0.107.1
//     (verified against the decomp), with ONE exception: the cost model's
//     CardEnergyCost._localModifiers list has no public accessor, and
//     SafePersistentCost needs the per-modifier LIFETIME that no public
//     method exposes. That single field read is guarded and falls back to
//     "unknown" (null) rather than to a wrong number.
//   - Null-safe: any game subsystem may be absent (no orbs for Ironclad, no
//     pets, empty potion slots, no active combat for deck/master_deck
//     cards). Prefer ?. chains + defaults; a top-level try/catch per
//     "category" logs and emits {"error": "..."} for that category only,
//     never lets one bad field take down the whole message.
//   - Cheap per-decision: combat_action is sent ~4x/s. Nothing here is
//     quadratic over the map graph -- SerializeMapGraph is never called from
//     combat_action, only from run-level (per-screen) messages (map_select's
//     handler plus ApplyEnvelope's MapCarryingTypes).
//
// Card cost fields (see phase1-target.md section 4, "clever things worth
// stealing" #2): `effective_cost` calls the engine's own
// CardEnergyCost.GetAmountToSpend() rather than re-deriving discount/X-cost
// math ourselves.

using System;
using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Orbs;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Unlocks;

namespace SpireMentor;

public static class SimStateExtractor
{
    // ----------------------------------------------------------------
    // Envelope: seed/act/floor/mod_version/run_state on every outbound
    // decision message. Fixes phase1-current.md gap #6 (inconsistent
    // presence across message types) and gap #2/#3/#4 (no relics/gold/deck
    // anywhere).
    // ----------------------------------------------------------------

    /// <summary>
    /// Run-level (non-combat) decision message types that carry the act map
    /// graph in their envelope. 2026-08-02 run-level dialect audit: the map
    /// was only ever attached to map_select, so every OFF-map run-policy
    /// decision on the live arm (Neow, the act-start Ancient relic offer =
    /// the boss-relic surface, any event/shop/rest before an act's first map
    /// screen, and the card_selects those open) was decided MAP-BLIND --
    /// obs.map/map_coord/act_floor all degenerate -- while headless_eval
    /// seeds the identical client cache via get_map() for any off-map
    /// decision (headless_eval.py:1510-1519). combat_action is deliberately
    /// absent (sent ~4x/s; SerializeMapGraph walks the whole act graph),
    /// card_select is included (a handful per floor, and the Neow-opened
    /// transform/remove picks are exactly the map-blind ones).
    /// </summary>
    private static readonly HashSet<string> MapCarryingTypes = new()
    {
        NonCombatBridgeProtocol.EventState,
        NonCombatBridgeProtocol.RestSiteState,
        NonCombatBridgeProtocol.ShopState,
        NonCombatBridgeProtocol.CardRewardState,
        NonCombatBridgeProtocol.RewardScreenState,
        NonCombatBridgeProtocol.TreasureState,
        NonCombatBridgeProtocol.BossRelicState,
        NonCombatBridgeProtocol.CardSelectState,
        NonCombatBridgeProtocol.CardBundleState,
        NonCombatBridgeProtocol.CrystalSphereState,
    };

    /// <summary>
    /// Mutates <paramref name="msg"/> in place, adding the common envelope
    /// fields. Safe to call with a null runState/player (e.g. between runs);
    /// everything degrades to defaults/empty collections.
    /// </summary>
    public static void ApplyEnvelope(Dictionary<string, object> msg, RunState? runState, Player? player)
    {
        // Act map graph on every RUN-LEVEL decision message (see
        // MapCarryingTypes). Handlers set msg["type"] before calling this
        // (verified for every call site); map_select keeps its own
        // handler-supplied copy via the ContainsKey guard.
        if (runState != null
            && msg.TryGetValue(NonCombatBridgeProtocol.TypeField, out object? typeVal)
            && typeVal is string typeStr
            && MapCarryingTypes.Contains(typeStr)
            && !msg.ContainsKey("map"))
        {
            try { msg["map"] = SerializeMapGraph(runState); }
            catch { /* map must never take down the envelope */ }
        }
        msg["seed"] = runState?.Rng.StringSeed ?? "";
        msg["act"] = (runState?.CurrentActIndex ?? 0) + 1;
        // WHICH act, not just its index. Act 1 ships two models (Overgrowth /
        // Underdocks, GH #544), so the index alone cannot name the room, and
        // every painted region downstream is keyed by this name — the combat
        // backdrop, the card-reward scene, the rest-site clearing, the map
        // parchment. Without it the workbench painted Overgrowth for all three
        // acts of every live run it replayed.
        //
        // `Id.Entry` is the act model's class name ("Overgrowth", "Underdocks",
        // "Hive", "Glory"), which is also its asset-directory name and matches
        // what the headless oracle reports through `act_name`. ActModel's own
        // `FilePathIdentifier` says the same thing but is protected.
        msg["act_name"] = SafeString(() => runState?.Act?.Id.Entry) ?? "";
        msg["floor"] = runState?.TotalFloor ?? 0;
        // The room the player stands in (RoomType name: "Event", "Shop",
        // "RestSite", ...). A screen that opens outside a fight (an event's
        // upgrade, a relic's grant) carries no room of its own, and the
        // Instinct student reads it (GH #1197).
        string? currentRoom = SafeString(() => runState?.CurrentRoom?.RoomType.ToString());
        if (!string.IsNullOrEmpty(currentRoom))
            msg["current_room"] = currentRoom;
        msg["mod_version"] = MainFile.ModVersion;
        // Which game build is running ("v0.107.1" / "v0.111.0"): the advisor
        // builds its engine for it and refuses a build it does not support.
        // Absent (every mod before the field) means v0.107.1. PROTOCOL.md s1.
        msg["game_version"] = SimGameVersion.Wire;
        msg["run_state"] = SerializeRunState(runState, player);
        // The run's RNG position: the once-hashed master seed every per-stream
        // salt mixes into (`RunRngSet.Seed`, which is what sts2-rs's
        // `RunRngSet::new` takes) plus each stream's read count. `seed` above
        // is the human-facing STRING seed and is not a substitute.
        //
        // Without these a state reconstruction has no RNG lineage at all — its
        // monster_ai and shuffle streams come from a default seed — so every
        // enemy intent and reshuffle order it predicts is a guess, and a guess
        // that misses is not evidence of anything. Same block, same names, as
        // the headless runner emits; the mirror's restore path is shared.
        msg["rng"] = RngState(runState, player);
        // Co-op: the same block for a replay that starts AT this board
        // (`coop_replay`), where the counters are exact. Kept off `rng`, which
        // the advisor reads as "the world owns the dice": live, teammates draw
        // from the shared streams between our decisions.
        if (SimMp.IsMultiplayer)
            msg["coop_rng"] = RngState(runState, player, multiplayer: true);
        // Co-op (PROTOCOL.md s1): the advisor plans for the local player
        // only; this says how many others share the fight and the map. Absent
        // (every mod before the field) means 1.
        msg["player_count"] = SimMp.PlayerCount;
        // Phase 1b stale-state guard (see SimProtocolHelpers.cs / PROTOCOL.md
        // "state_id"): every outbound message gets a fresh, monotonically
        // increasing id here so a handler can compare it against an optional
        // "state_id" the client echoes back on its reply.
        msg["state_id"] = SimProtocolHelpers.NextStateId();
    }

    /// <summary>A stream's read count (SimGameApi: the member moved in v0.111.0).</summary>
    private static int Cursor(Rng r) => SimGameApi.Counter(r);

    /// <summary>
    /// `{"run_seed": uint (v0.107.1) | ulong (v0.111.0), "counters": {stream: readCount}}` — the run's RNG
    /// position, keyed by the same snake_case stream names sts2-rs uses so the
    /// two sides line up field-for-field. Empty when no run is active, and in
    /// co-op: teammates draw from the shared streams between our actions, and
    /// each player's own streams are seeded by slot, so no lineage we could
    /// send would hold.
    /// </summary>
    private static Dictionary<string, object?> RngState(RunState? runState, Player? player, bool multiplayer = false)
    {
        var d = new Dictionary<string, object?>();
        var rng = runState?.Rng;
        if (rng == null || SimMp.IsMultiplayer != multiplayer) return d;
        try
        {
            // Built LOCALLY and published as a pair. A partial block here is
            // worse than no block: the consumer
            // (`combat_mirror.reconcile`) reads the presence of `run_seed`
            // alone as "the world owns the dice", so it stops carrying its own
            // valid cursors — and a `state_from_dict` with a seed and no
            // counters rebuilds every stream at count 0. Seed-without-counters
            // therefore does not degrade to the pre-field behaviour, it
            // actively destroys RNG lineage that was previously intact.
            object seed = SimGameApi.RunSeed(rng);
            var c = new Dictionary<string, object?>
            {
                ["up_front"] = Cursor(rng.UpFront),
                ["shuffle"] = Cursor(rng.Shuffle),
                ["combat_card_generation"] = Cursor(rng.CombatCardGeneration),
                ["combat_potion_generation"] = Cursor(rng.CombatPotionGeneration),
                ["combat_card_selection"] = Cursor(rng.CombatCardSelection),
                ["combat_energy_costs"] = Cursor(rng.CombatEnergyCosts),
                ["combat_targets"] = Cursor(rng.CombatTargets),
                ["monster_ai"] = Cursor(rng.MonsterAi),
                ["niche"] = Cursor(rng.Niche),
                ["combat_orbs"] = Cursor(rng.CombatOrbGeneration),
            };
            // Solo only (co-op returned above), so the local player is
            // Players[0]: a caller without a player must not drop the three
            // player streams and publish the partial block warned about above.
            var prng = player?.PlayerRng ??
                       (runState!.Players is { Count: > 0 } players ? players[0].PlayerRng : null);
            if (prng != null)
            {
                c["rewards"] = Cursor(prng.Rewards);
                c["shops"] = Cursor(prng.Shops);
                c["transformations"] = Cursor(prng.Transformations);
            }
            d["run_seed"] = seed;
            d["counters"] = c;
        }
        catch
        {
            // All-or-nothing: hand back an EMPTY block, which every consumer
            // already treats as "this producer does not carry the run's dice".
            d.Clear();
        }
        return d;
    }

    public static Dictionary<string, object?> SerializeRunState(RunState? runState, Player? player)
    {
        try
        {
            var potions = new List<Dictionary<string, object?>>();
            if (player != null)
            {
                int slot = 0;
                foreach (PotionModel? potion in player.PotionSlots)
                {
                    potions.Add(SerializePotionSlot(potion, slot));
                    slot++;
                }
            }

            var relics = new List<Dictionary<string, object?>>();
            if (player != null)
            {
                foreach (RelicModel relic in player.Relics)
                    relics.Add(SerializeRelic(relic));
            }

            var deck = new List<Dictionary<string, object?>>();
            if (player != null)
            {
                foreach (CardModel card in player.Deck.Cards)
                    deck.Add(SerializeCard(card));
            }

            return new Dictionary<string, object?>
            {
                ["gold"] = player?.Gold ?? 0,
                ["hp"] = player?.Creature?.CurrentHp ?? 0,
                ["max_hp"] = player?.Creature?.MaxHp ?? 0,
                ["potions"] = potions,
                ["potion_slot_count"] = player?.MaxPotionCount ?? 0,
                ["relics"] = relics,
                ["master_deck"] = deck,
                ["ascension"] = runState?.AscensionLevel ?? 0,
                // The two facts the run agent's boss win value keys on
                // (sts2-mcts `boss_win_carry`, Rust `is_last_act` /
                // `awaiting_second_boss`): the run's last boss values only
                // winning. Null when there is no run to read.
                ["is_last_act"] = runState == null ? null : (bool?)(runState.CurrentActIndex >= runState.Acts.Count - 1),
                ["awaiting_second_boss"] = runState == null ? null : (bool?)SafeBool(() => IsFirstOfDoubleBoss(runState)),
                // The run's game mode, lower-cased (`standard`, `daily`,
                // `dread`, `blitz`, ...), and a Dread run's act dominion
                // (v0.113.0; null in a standard run and inside the act's boss
                // room). The advisor rebuilds a Dread fight from them
                // (`realgame_adapter.to_headless_combat_play`, GH #1346).
                ["game_mode"] = runState == null ? null : SafeString(() => runState.GameMode.ToString().ToLowerInvariant()),
                ["dominion"] = DominionEntry(runState),
                ["character"] = player?.Character?.Id.Entry,
                ["unlocked_epochs"] = SerializeUnlockedEpochs(runState, player),
            };
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing run_state: {ex.Message}");
            return new Dictionary<string, object?> { ["error"] = "run_state_serialization_failed" };
        }
    }

    /// <summary>
    /// The epoch ids this run's UnlockState has REVEALED (GH #374).
    ///
    /// Every character card pool overrides
    /// <c>CardPoolModel.FilterThroughEpochs(UnlockState, cards)</c> to prune
    /// cards behind unrevealed epochs, and <c>GetUnlockedCards</c>
    /// (CardPoolModel.cs:83-96) runs that filter before ANY consumer sees the
    /// pool -- combat generation, card rewards and shop stock alike. The
    /// engine had no UnlockState concept, so its pools ran too large and its
    /// combat_card_generation cursor drifted by exactly the missing epoch's
    /// size (GH #367).
    ///
    /// Stage 1 inferred the save's unlock state from a corpus census and
    /// hardcoded it in the Python driver. That is a snapshot of one save at
    /// one moment: it goes stale silently the instant the timeline advances,
    /// and it is wrong for anyone else's save. This makes the producer say it.
    ///
    /// Source choice matters. <c>UnlockState</c>'s own doc-comment warns that
    /// using <c>SaveManager.Instance.Progress</c> during a run can include
    /// epochs unlocked between a save and a load, which would diverge from
    /// what the run itself is generating against. So this reads the RUN's
    /// UnlockState (RunState.cs:499 -- the superset over all players, built at
    /// RunState.cs:616 from each Player.UnlockState), falling back to the
    /// single player's when there is no run yet.
    ///
    /// Emits the raw <c>ToSerializable().UnlockedEpochs</c> list, i.e. what C#
    /// considers REVEALED, and lets the consumer decide what "locked" means
    /// for the epochs it models -- C# carries many epochs the engine does not
    /// (Relic1-5, Silent1/3/4/6, Underdocks, Darv...), so inverting here would
    /// bake this engine's coverage into the wire.
    ///
    /// Returns null (NOT an empty list) when the unlock state is unavailable.
    /// The distinction is load-bearing: an empty list is a legitimate
    /// UnlockState.none -- a save that has revealed NOTHING -- whereas null
    /// means "this producer could not tell you", and a consumer that treated
    /// the two alike would lock all 60 gated cards on a serialization slip.
    /// </summary>
    private static List<string>? SerializeUnlockedEpochs(RunState? runState, Player? player)
    {
        try
        {
            UnlockState? unlocks = runState?.UnlockState ?? player?.UnlockState;
            return unlocks?.ToSerializable()?.UnlockedEpochs;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing unlocked_epochs: {ex.Message}");
            return null;
        }
    }

    // ----------------------------------------------------------------
    // Cards -- shared serializer for hand/piles/deck/rewards/selects.
    // ----------------------------------------------------------------

    /// <summary>
    /// Serializes a single card. <paramref name="includeLegality"/> adds
    /// per-choice playability fields (playable/unplayable_reason/
    /// valid_target_indices) -- only meaningful when the card is a live
    /// hand-play choice; leave false for deck/pile/reward listings.
    /// </summary>
    public static Dictionary<string, object?> SerializeCard(CardModel card, bool includeLegality = false)
    {
        var data = new Dictionary<string, object?>
        {
            ["id"] = card.Id.Entry,
            ["name"] = card.Title,
            ["description"] = SafeDescription(card),
            ["cost"] = SafeCost(card),
            ["base_cost"] = SafeBaseCost(card),
            // What `base_cost` becomes once this turn's cost modifiers wear
            // off. Only present when it can differ — see SafePersistentCost.
            ["persistent_cost"] = SafePersistentCost(card),
            // What `base_cost` becomes the moment the card is PLAYED — a
            // different boundary from persistent_cost. See SafePlayedCost.
            ["played_cost"] = SafePlayedCost(card),
            ["stable_cost"] = SafeStableCost(card),
            ["effective_cost"] = SafeEffectiveCost(card),
            // The STAR half of the cost model, for the Regent star cards. A
            // card made free this turn (Splash, Discovery, Infernal Blade, the
            // generative potions -- `SetToFreeThisTurn`) is free in stars as
            // well as energy, and the energy fields above cannot say so. See
            // SafeStarCost. Null for every card without a star cost.
            ["star_cost"] = SafeStarCost(card),
            ["persistent_star_cost"] = SafePersistentStarCost(card),
            ["costs_x"] = card.EnergyCost.CostsX,
            ["type"] = card.Type.ToString(),
            ["rarity"] = card.Rarity.ToString(),
            ["target_type"] = card.TargetType.ToString(),
            ["upgrade_level"] = card.CurrentUpgradeLevel,
            ["is_upgradable"] = card.IsUpgradable,
            // GH #592. The game's OWN verdict on whether this card can appear
            // on a removal screen -- `CardModel.IsRemovable`, the single
            // filter `CardSelectCmd.FromDeckForRemoval` applies. The shop's
            // remove_card fan-out used to reconstruct this client-side from
            // the card id plus the `enchantment` field, and got it wrong twice:
            // once offering Eternal curses (Ascender's Bane, Enthralled) the
            // screen withholds, and once on a plain `OUTBREAK` with no
            // enchantment on the wire at all -- 25 of 27 deck cards offered,
            // the two missing ones exactly the two the fan-out over-offered
            // (logs/f7-mirror-check19, Silent A8 floor 42). A reconstruction
            // cannot be audited against a keyword set it cannot see; the
            // producer can just say.
            ["is_removable"] = card.IsRemovable,
            ["exhaust"] = card.Keywords.Contains(CardKeyword.Exhaust),
            ["innate"] = card.Keywords.Contains(CardKeyword.Innate),
            ["retain"] = card.Keywords.Contains(CardKeyword.Retain),
            ["ethereal"] = card.Keywords.Contains(CardKeyword.Ethereal),
            ["will_exhaust"] = SafeBool(() => card.ExhaustOnNextPlay),
            ["will_retain"] = SafeBool(() => card.ShouldRetainThisTurn),
            // GH #370. The Sly twins of `retain` / `will_retain` above. `sly`
            // is the keyword set (intrinsic, plus whatever `AddKeyword` put
            // there — MasterPlanner marks a played Skill Sly for the REST OF
            // THE COMBAT that way); `sly_this_turn` additionally folds in the
            // private single-turn `_hasSingleTurnSly` that Hand Trick sets and
            // `EndOfTurnCleanup` clears. The consumer needs both to tell the
            // two lifetimes apart — see CardModel.cs:620.
            ["sly"] = card.Keywords.Contains(CardKeyword.Sly),
            ["sly_this_turn"] = SafeBool(() => card.IsSlyThisTurn),
            ["is_curse"] = card.Type == CardType.Curse,
            ["is_status"] = card.Type == CardType.Status,
            ["pile"] = SafeString(() => card.Pile?.Type.ToString()),
            // The card's DynamicVars as lowercased name -> BaseValue — the
            // instance's CURRENT base stats (post-upgrade, post-enchantment,
            // post-permanent-growth). Twin of the headless
            // RunSimulator.SerializeCombatCard `stats` block; the shared
            // consumer (sts2_hint.adapter) maps `damage`/`block` onto the
            // engine's base_damage/base_block. Without this the live arm
            // rebuilt every Sharp/Nimble-enchanted card and every Rampage-
            // style permanent growth at its registry value — a per-play
            // planning error the DLL arm did not have. Null when empty.
            ["stats"] = CardStats(card),
        };

        // Kept conditional (only present when true) to match the pre-phase-1
        // schema's "upgraded" semantics that existing consumers may already
        // rely on; `upgrade_level`/`is_upgradable` above are the new,
        // always-present replacements.
        if (card.IsUpgraded)
            data["upgraded"] = true;

        // Per-card affliction (Bound from the Queen's ChainsOfBinding,
        // Tainted from Infested Prism, ...). Wire name = the C# class name,
        // which sts2_rs's CardAfflictionKind mapping pins 1:1. Without it a
        // reconstructed search state plans as if every afflicted card were
        // freely playable (live sweep-9 Queen forensics, 2026-07-13).
        AfflictionModel? affliction = null;
        try
        {
            affliction = card.Affliction;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error reading affliction for {SafeCardId(card)}: {ex.Message}");
        }
        if (affliction != null)
        {
            data["affliction"] = affliction.GetType().Name;
            int stacks = 1;
            try { stacks = affliction.Amount; } catch { }
            data["affliction_stacks"] = stacks;
        }

        // Run-persistent enchantment (Nimble/Sharp/Steady/...). Emitted as
        // the canonical Id.Entry ("NIMBLE") — the engine resolves it via
        // `EnchantmentId::from_wire_name`, which normalizes case/punctuation
        // and accepts both this form and the headless localized title.
        // Amount follows the headless convention: only present when nonzero
        // (the engine reads absent as one stack — the scaling enchantments
        // Nimble/Sharp put their whole payload here). Without these the live
        // reconstruction dropped every enchantment outright: missing Retain
        // (Steady), missing +N block/damage (Nimble/Sharp), missing cost
        // edits already folded into the cost fields but re-derivable hooks
        // lost. Mirrors RunSimulator.SerializeCombatCard.
        EnchantmentModel? enchantment = null;
        try
        {
            enchantment = card.Enchantment;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error reading enchantment for {SafeCardId(card)}: {ex.Message}");
        }
        if (enchantment != null)
        {
            data["enchantment"] = SafeString(() => enchantment.Id.Entry);
            int enchAmount = 0;
            try { enchAmount = enchantment.Amount; } catch { }
            if (enchAmount != 0)
                data["enchantment_amount"] = enchAmount;
        }

        if (includeLegality)
        {
            bool playable = false;
            string? unplayableReason = null;
            try
            {
                playable = card.CanPlay(out UnplayableReason reason, out AbstractModel? _);
                unplayableReason = reason == UnplayableReason.None ? null : reason.ToString();
            }
            catch (Exception ex)
            {
                Logger.Log($"[SimStateExtractor] Error computing playability for {SafeCardId(card)}: {ex.Message}");
            }

            data["playable"] = playable;
            data["unplayable_reason"] = unplayableReason;
            data["valid_target_indices"] = ComputeValidTargetIndices(card);
        }

        int? returnRound = ReturnIfPlayedRound(card);
        if (returnRound != null)
        {
            data["combat_vars"] = new Dictionary<string, object?>
            {
                ["return_if_played_round"] = returnRound,
            };
        }

        // Extra plays the instance gained this combat (Soldier's Stew's +1 on
        // every Strike, Hidden Gem, Transfigure). A rebuilt board without it
        // played a Stewed Strike once where the game plays it twice.
        try
        {
            if (card.BaseReplayCount != 0)
            {
                data["base_replay_count"] = card.BaseReplayCount;
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error reading replay count for {SafeCardId(card)}: {ex.Message}");
        }

        return data;
    }

    /// <summary>
    /// Bolas and Thrumming Hatchet come back to hand at a turn start when they
    /// were played on the owner's previous turn (`BeforeHandDraw`:
    /// `CardPlaysFinished.Any(e => e.HappenedLastPlayerTurn(Owner) &&
    /// e.CardPlay.Card == this)`). The engine keeps that as the round of the
    /// play (`return_if_played_round`), which it cannot see on a rebuilt
    /// board: the round this card was played this turn or last, else null.
    /// </summary>
    private static int? ReturnIfPlayedRound(CardModel card)
    {
        string id = SafeCardId(card);
        if (id != "BOLAS" && id != "THRUMMING_HATCHET")
            return null;
        try
        {
            CombatState? state = CombatManager.Instance?.DebugOnlyGetState();
            CombatHistory? history = CombatManager.Instance?.History;
            if (state == null || history == null)
                return null;
            foreach (CardPlayFinishedEntry e in history.CardPlaysFinished)
            {
                if (!ReferenceEquals(e.CardPlay?.Card, card))
                    continue;
                if (e.HappenedThisTurn(state))
                    return state.RoundNumber;
                if (card.Owner != null && e.HappenedLastPlayerTurn(card.Owner))
                    return state.RoundNumber - 1;
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Could not read {id}'s last play: {ex.Message}");
        }
        return null;
    }

    private static List<int> ComputeValidTargetIndices(CardModel card)
    {
        var indices = new List<int>();
        try
        {
            if (card.TargetType != TargetType.AnyEnemy)
                return indices;

            ICombatState? cs = card.CombatState;
            if (cs == null)
                return indices;

            IReadOnlyList<Creature> enemies = cs.Enemies;
            for (int i = 0; i < enemies.Count; i++)
            {
                if (card.IsValidTarget(enemies[i]))
                    indices.Add(i);
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error computing valid_target_indices for {SafeCardId(card)}: {ex.Message}");
        }
        return indices;
    }

    private static string SafeCardId(CardModel card)
    {
        try { return card.Id.Entry; } catch { return "UNKNOWN"; }
    }

    /// <summary>
    /// The card's DynamicVar bag as lowercased name -> (int)BaseValue.
    /// Kept identical on purpose to the headless
    /// <c>RunSimulator.SerializeCombatCard</c> stats block (and to this
    /// file's <see cref="PowerVars"/> for powers) so both producers hand the
    /// shared consumer the same shape. Null (field present, value null)
    /// rather than an empty dict when there is nothing to say; any failure
    /// is a lost fidelity nicety, never a reason to drop the card.
    /// </summary>
    private static Dictionary<string, object?>? CardStats(CardModel card)
    {
        try
        {
            var vars = card.DynamicVars?.Values;
            if (vars == null) return null;
            var stats = new Dictionary<string, object?>();
            foreach (var dv in vars)
                stats[dv.Name.ToLowerInvariant()] = (int)dv.BaseValue;
            return stats.Count > 0 ? stats : null;
        }
        catch { return null; }
    }

    private static string SafeDescription(CardModel card)
    {
        try { return card.GetDescriptionForPile(PileType.None); }
        catch { return ""; }
    }

    private static int SafeCost(CardModel card)
    {
        try { return card.EnergyCost.GetWithModifiers(CostModifiers.All); }
        catch { return card.EnergyCost.Canonical; }
    }

    /// <summary>
    /// The card instance's OWN cost: upgrade-adjusted base with its LOCAL
    /// modifiers applied (Stomp's per-attack shave, Eidolon's until-played
    /// zero) and the GLOBAL power hooks (FreeAttack, Tangled, Enthralled)
    /// excluded — exactly what the engine keeps in `Card.cost`, so a state
    /// reconstruction can rebuild from it and re-derive the globals from the
    /// powers instead of baking a transient discount in permanently.
    ///
    /// NOT <c>Canonical</c>, which is the *printed* cost and therefore misses
    /// permanent upgrade cost changes as well (decomp: <c>CostModifiers.None</c>
    /// reflects an upgrade, <c>Canonical</c> does not).
    ///
    /// -1 is the engine's single "not a real cost" sentinel, covering both
    /// X-cost cards and unplayable ones (its Dazed/Burn specs use -1 the same
    /// way its Whirlwind/Volley specs do); the game reports 0 for X and clamps
    /// unplayables to 0, either of which is indistinguishable from a genuinely
    /// free card.
    ///
    /// Null when the cost model cannot be read at all — NOT -1, which is a
    /// meaningful value the consumer decodes as X-cost/unplayable. The old
    /// fallback (<c>card.EnergyCost.Canonical</c>) sat outside any guard and
    /// would itself throw on the most likely cause of getting here, a null or
    /// throwing <c>EnergyCost</c>. Same nullable shape as the headless
    /// <c>RunSimulator.BaseEnergyCost</c>; kept identical on purpose.
    /// </summary>
    private static int? SafeBaseCost(CardModel card)
    {
        try
        {
            var ec = card.EnergyCost;
            if (ec == null) return null;
            if (ec.CostsX) return -1;
            var v = ec.GetWithModifiers(CostModifiers.Local);
            return v < 0 ? -1 : v;
        }
        catch { return null; }
    }

    // CardEnergyCost._localModifiers — the one piece of the cost model with no
    // public accessor. LocalCostModifier and every member read off it are
    // public, so this is a single field read, not a reimplementation.
    private static readonly System.Reflection.FieldInfo? LocalModifiersField =
        typeof(CardEnergyCost).GetField(
            "_localModifiers",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);

    /// <summary>
    /// What <see cref="SafeBaseCost"/> becomes once this turn's cost modifiers
    /// wear off — the card's cost after C# <c>EndOfTurnCleanup()</c>.
    ///
    /// A local modifier carries a LIFETIME (EndOfCombat / EndOfTurn /
    /// WhenPlayed) that one number cannot express. Stomp's "1 less per Attack
    /// played THIS TURN" and Enlightenment's "costs 1 for the rest of COMBAT"
    /// both arrive as a cheaper card, but only the first springs back at turn
    /// start — so a state rebuilt from <c>base_cost</c> alone keeps every
    /// transient discount forever. Same field, same reasoning, as the headless
    /// runner's <c>PersistentEnergyCost</c>; kept identical on purpose.
    ///
    /// Null when it cannot differ from <c>base_cost</c> (no local modifiers,
    /// X-cost, canonical/negative base) or when the read fails.
    /// </summary>
    private static int? SafePersistentCost(CardModel card) =>
        SafeFoldLocalModifiers(card, LocalCostModifierExpiration.EndOfTurn);

    /// <summary>
    /// What this card's cost becomes once it has been PLAYED — the local
    /// modifiers re-folded without the WhenPlayed ones, mirroring
    /// CardEnergyCost.AfterCardPlayedCleanup(). The game's "costs N this turn"
    /// helpers are really SetThisTurnOrUntilPlayed (EndOfTurn | WhenPlayed,
    /// whichever comes first), so this is NOT the same number as
    /// SafePersistentCost, and a consumer that only expires discounts at the
    /// turn boundary keeps a spent one alive on the played card.
    /// </summary>
    private static int? SafePlayedCost(CardModel card) =>
        SafeFoldLocalModifiers(card, LocalCostModifierExpiration.WhenPlayed);

    /// <summary>
    /// The cost once BOTH transient edges have passed. Load-bearing, though not
    /// because the other two collide: one combined `EndOfTurn | WhenPlayed`
    /// modifier folds to `(persistent, played) = (base, base)` while two
    /// separate modifiers fold to `(M2(base), M1(base))`, which differ unless
    /// both are no-ops. What the pair cannot say is how much of the shave
    /// SURVIVES the first edge — combined, the whole shave goes at whichever
    /// fires first; split, each edge takes only its own half. This third number
    /// is the fixed point that separates those. Kept identical on purpose to
    /// the headless `RunSimulator.StableEnergyCost`.
    /// </summary>
    private static int? SafeStableCost(CardModel card) =>
        SafeFoldLocalModifiers(
            card, LocalCostModifierExpiration.EndOfTurn | LocalCostModifierExpiration.WhenPlayed);

    private static int? SafeFoldLocalModifiers(CardModel card, LocalCostModifierExpiration expiring)
    {
        try
        {
            var ec = card.EnergyCost;
            if (ec == null || ec.CostsX || !ec.HasLocalModifiers || card.IsCanonical) return null;
            // GetWithModifiers(None) is the private `_base`: the permanent,
            // upgrade-adjusted cost to re-fold from.
            var cost = ec.GetWithModifiers(CostModifiers.None);
            if (cost < 0) return null;
            if (LocalModifiersField?.GetValue(ec) is not IEnumerable<LocalCostModifier> mods) return null;
            foreach (var m in mods)
            {
                if ((m.Expiration & expiring) != 0) continue;
                cost = m.Modify(cost);
            }
            return Math.Max(0, cost);
        }
        catch { return null; }
    }

    /// <summary>
    /// The card's current STAR cost with its temporary costs applied and the
    /// global hooks (VoidForm, Brilliant Scarf) excluded -- C#
    /// <c>CurrentStarCost</c>, the star twin of <see cref="SafeBaseCost"/>.
    ///
    /// <c>SetToFreeThisTurn</c> is <c>SetThisTurnOrUntilPlayed(0)</c> on the
    /// energy cost PLUS <c>SetStarCostThisTurn(0)</c>. The consumer rebuilds
    /// the energy half from <c>base_cost</c>; without this it rebuilt a
    /// generated Regent star card at its printed star cost, so a Silent's
    /// Splash'd Falling Star (free in the game) needed 2 stars the Silent can
    /// never have, the search listed it unplayable, and it ended the turn
    /// holding a free attack.
    ///
    /// Null when the card has no star cost (<c>BaseStarCost</c> &lt; 0, the
    /// default for every non-Regent card), for X star cost (Stardust), or when
    /// the read fails. Kept identical on purpose to the headless
    /// <c>RunSimulator.SerializeCombatCard</c> star fields.
    /// </summary>
    private static int? SafeStarCost(CardModel card)
    {
        try
        {
            if (card.HasStarCostX || card.BaseStarCost < 0) return null;
            return Math.Max(0, card.CurrentStarCost);
        }
        catch { return null; }
    }

    /// <summary>
    /// What <see cref="SafeStarCost"/> becomes once this turn's temporary
    /// star costs wear off -- C# <c>GetStarCostThisCombat()</c>. Separates
    /// <c>SetToFreeThisTurn</c> (0 now, printed cost next turn) from
    /// <c>SetToFreeThisCombat</c> (Touch of Insanity: 0 for the whole fight).
    /// Same null cases as <see cref="SafeStarCost"/>.
    /// </summary>
    private static int? SafePersistentStarCost(CardModel card)
    {
        try
        {
            if (card.HasStarCostX || card.BaseStarCost < 0) return null;
            return Math.Max(0, card.GetStarCostThisCombat());
        }
        catch { return null; }
    }

    private static int SafeEffectiveCost(CardModel card)
    {
        try { return card.EnergyCost.GetAmountToSpend(); }
        catch { return SafeCost(card); }
    }

    // `RunState.Dominion` exists from v0.113.0 on; one DLL ships for every
    // game build, so it is read by name.
    private static readonly System.Reflection.PropertyInfo? DominionProperty =
        typeof(RunState).GetProperty("Dominion",
            System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance);

    /// <summary>
    /// The act's Dread dominion as its model id entry (`KAISER_CRAB_DOMINION`),
    /// or null: no run, a build without Dread, a standard run, or the act's
    /// boss room, where the game has removed it.
    /// </summary>
    private static string? DominionEntry(RunState? runState)
    {
        if (runState == null || DominionProperty == null)
            return null;
        return SafeString(() => (DominionProperty.GetValue(runState) as AbstractModel)?.Id.Entry);
    }

    /// <summary>True on the first boss of an act that has two: the run is
    /// still standing on BossMapPoint while a SecondBossMapPoint exists.</summary>
    internal static bool IsFirstOfDoubleBoss(RunState? runState)
    {
        if (runState?.Map?.SecondBossMapPoint == null)
            return false;
        MapCoord? here = runState.CurrentMapCoord;
        return here.HasValue && here.Value == runState.Map.BossMapPoint.coord;
    }

    private static bool SafeBool(Func<bool> f)
    {
        try { return f(); } catch { return false; }
    }

    private static string? SafeString(Func<string?> f)
    {
        try { return f(); } catch { return null; }
    }

    /// <summary>
    /// Full pile contents in engine order. For the draw pile, index 0 is the
    /// next card that will be drawn (verified against CardPile.cs/
    /// CardPileCmd.Draw in the v0.107.1 decomp -- FirstOrDefault() is
    /// explicitly the "Top"/next-drawn card).
    /// </summary>
    public static Dictionary<string, object?> SerializePile(CardPile? pile, bool includeLegality = false)
    {
        var cards = new List<Dictionary<string, object?>>();
        try
        {
            if (pile != null)
            {
                foreach (CardModel card in pile.Cards)
                    cards.Add(SerializeCard(card, includeLegality));
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing pile: {ex.Message}");
        }

        return new Dictionary<string, object?>
        {
            ["type"] = pile?.Type.ToString(),
            ["count"] = pile?.Cards.Count ?? 0,
            ["cards"] = cards,
        };
    }

    // ----------------------------------------------------------------
    // Relics / potions
    // ----------------------------------------------------------------

    /// The once-per-combat latches no public accessor exposes, keyed by relic
    /// id. Kept identical on purpose to <c>RunSimulator.RelicLatchFields</c>.
    ///
    /// These relics declare no counter — <c>ShowCounter</c> is false and there
    /// is no UI badge — but their spent/unspent bit IS the state a
    /// reconstruction must not lose: a mirror that rebuilds Vambrace unspent
    /// grants its block a second time in the same fight. Polarity is
    /// 1 = already spent, matching the engine's <c>VAMBRACE_USED = 1</c>.
    private static readonly System.Reflection.FieldInfo? VambraceLatch =
        LatchField("Vambrace", "_blockGainedThisCombat");

    private static readonly System.Reflection.FieldInfo? RuinedHelmetLatch =
        LatchField("RuinedHelmet", "_usedThisCombat");

    // First-Power-card-this-combat 7-block grant (v27wr sweep: 51 re-armed
    // re-grants at exactly -7). Same allowlist entry as RunSimulator's.
    private static readonly System.Reflection.FieldInfo? PermafrostLatch =
        LatchField("Permafrost", "_activatedThisCombat");

    // First-HP-loss-this-combat draw 3 (a co-op replay drew it again on the
    // next hit). Same allowlist entry as RunSimulator's.
    private static readonly System.Reflection.FieldInfo? CentennialPuzzleLatch =
        LatchField("CentennialPuzzle", "_usedThisCombat");

    // First debuffing card of a combat doubles its debuffs; spent, it is the
    // engine's UNSETTLING_LAMP_FINISHED = 2 (not 1: the engine's 1 is "a card
    // captured, mid-play"). Rebuilt unspent, a teammate's Bash+ applied
    // Vulnerable 6 on floor 31 (GH #989). Same entry as RunSimulator's.
    private static readonly System.Reflection.FieldInfo? UnsettlingLampLatch =
        LatchField("UnsettlingLamp", "_isFinishedTriggering");

    // First card of a combat is played twice; it stops glowing once fired.
    // Rebuilt unspent, the mirror played the next card twice too (Spire Bench
    // seed 170000220, GH #1745). Same entry as RunSimulator's.
    private static readonly System.Reflection.FieldInfo? ThrowingAxeLatch =
        LatchField("ThrowingAxe", "_usedThisCombat");

    // Once per run: the death it prevented spends it (`_wasUsed`). Rebuilt
    // unspent, a lethal hit read as a 50% heal (Spire Bench seed 180001448).
    // Same entry as RunSimulator's.
    private static readonly System.Reflection.FieldInfo? LizardTailLatch =
        LatchField("LizardTail", "_wasUsed");

    private static System.Reflection.FieldInfo? LatchField(string typeName, string fieldName)
    {
        try
        {
            var t = typeof(RelicModel).Assembly.GetType(
                "MegaCrit.Sts2.Core.Models.Relics." + typeName);
            return t?.GetField(
                fieldName,
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        }
        catch { return null; }
    }

    /// <summary>`_isActivating` per relic type (null: the type has none).</summary>
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, System.Reflection.FieldInfo?>
        ActivatingFields = new();

    /// <summary>
    /// What <c>DisplayAmount</c> returns when the relic is NOT activating,
    /// per relic type: the count property it reads (the first one the type
    /// has: LastingCandy's is <c>CombatRewardsSeen</c> on v0.111.0,
    /// <c>CombatsSeen</c> on v0.107.1) and the modulus it takes, a DynamicVar
    /// name or a constant (0: none). Transcribed from each relic's
    /// <c>DisplayAmount</c> getter, identical on both builds otherwise.
    /// </summary>
    private static readonly Dictionary<string, (string[] Count, string? ModVar, int ModConst)> SettledCounters = new()
    {
        ["BookOfFiveRings"] = (new[] { "CardsAddedSinceLastTrigger" }, null, 0),
        ["FakeHappyFlower"] = (new[] { "TurnsSeen" }, null, 0),
        ["GalacticDust"] = (new[] { "StarsSpent" }, "Stars", 0),
        ["HappyFlower"] = (new[] { "TurnsSeen" }, null, 0),
        ["IronClub"] = (new[] { "CardsPlayed" }, "Cards", 0),
        ["JossPaper"] = (new[] { "CardsExhausted" }, null, 0),
        ["Kunai"] = (new[] { "AttacksPlayedThisTurn" }, "Cards", 0),
        ["Kusarigama"] = (new[] { "AttacksPlayedThisTurn" }, "Cards", 0),
        ["LastingCandy"] = (new[] { "CombatRewardsSeen", "CombatsSeen" }, null, 2),
        ["LetterOpener"] = (new[] { "SkillsPlayedThisTurn" }, "Cards", 0),
        ["Nunchaku"] = (new[] { "AttacksPlayed" }, "Cards", 0),
        ["OrnamentalFan"] = (new[] { "AttacksPlayedThisTurn" }, "Cards", 0),
        ["PaelsWing"] = (new[] { "RewardsSacrificed" }, "Sacrifices", 0),
        ["PenNib"] = (new[] { "AttacksPlayed" }, null, 10),
        ["Pendulum"] = (new[] { "TurnsSeen" }, null, 0),
        ["PollinousCore"] = (new[] { "TurnsSeen" }, null, 0),
        ["Shuriken"] = (new[] { "AttacksPlayedThisTurn" }, "Cards", 0),
        ["ToyBox"] = (new[] { "CombatsSeen" }, "Combats", 0),
        ["TuningFork"] = (new[] { "SkillsPlayed" }, null, 0),
    };

    /// <summary>
    /// <c>DisplayAmount</c> as it reads once the relic's activation flash is
    /// over. About twenty counter relics (Joss Paper, Pen Nib, Kunai, ...)
    /// show their threshold instead of their count for the second
    /// <c>DoActivateVisuals</c> holds <c>IsActivating</c>: a board sent in
    /// that second read Joss Paper 5 where it had just reset to 0, and the
    /// rebuilt relic drew on the next exhaust (GH #989). Read-only (the mod
    /// does not affect gameplay): while the flag is up, the count the getter
    /// would return without it is computed from the relic's own count
    /// property (<see cref="SettledCounters"/>); a relic not in that table, or
    /// one whose property cannot be read, keeps <c>DisplayAmount</c>.
    /// </summary>
    private static int SettledDisplayAmount(RelicModel relic)
    {
        var field = ActivatingFields.GetOrAdd(relic.GetType(), t =>
        {
            var f = t.GetField(
                "_isActivating",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            return f?.FieldType == typeof(bool) ? f : null;
        });
        if (field == null || field.GetValue(relic) is not true)
        {
            return relic.DisplayAmount;
        }
        try
        {
            string name = relic.GetType().Name;
            if (name == "StoneCalendar")
            {
                // Its getter: -1 outside combat or once the damage turn is
                // reached, else the owner's turn number.
                int turn = relic.Owner?.PlayerCombatState?.TurnNumber ?? -1;
                int damageTurn = relic.DynamicVars["DamageTurn"].IntValue;
                return turn < 0 || turn >= damageTurn ? -1 : turn;
            }
            if (!SettledCounters.TryGetValue(name, out var spec))
            {
                return relic.DisplayAmount;
            }
            int? count = null;
            foreach (string prop in spec.Count)
            {
                var p = relic.GetType().GetProperty(
                    prop,
                    System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic
                    | System.Reflection.BindingFlags.Instance);
                if (p?.GetValue(relic) is int n)
                {
                    count = n;
                    break;
                }
            }
            if (count == null)
            {
                return relic.DisplayAmount;
            }
            int mod = spec.ModVar != null ? relic.DynamicVars[spec.ModVar].IntValue : spec.ModConst;
            return mod > 0 ? count.Value % mod : count.Value;
        }
        catch
        {
            return relic.DisplayAmount;
        }
    }

    private static int? SafeRelicCounter(RelicModel relic)
    {
        try
        {
            if (relic.ShowCounter) return SettledDisplayAmount(relic);
            var (latch, spent) = relic.Id.Entry switch
            {
                "VAMBRACE" => (VambraceLatch, 1),
                "RUINED_HELMET" => (RuinedHelmetLatch, 1),
                "PERMAFROST" => (PermafrostLatch, 1),
                "CENTENNIAL_PUZZLE" => (CentennialPuzzleLatch, 1),
                "UNSETTLING_LAMP" => (UnsettlingLampLatch, 2),
                "THROWING_AXE" => (ThrowingAxeLatch, 1),
                "LIZARD_TAIL" => (LizardTailLatch, 1),
                _ => (null, 0),
            };
            if (latch == null) return null;
            return (latch.GetValue(relic) is bool b && b) ? spent : 0;
        }
        catch { return null; }
    }

    /// <summary>
    /// Relic counter: uses the generic public RelicModel.ShowCounter/
    /// DisplayAmount pair (the same mechanism the game's own UI badge uses)
    /// rather than casting to ~30 individual relic subclasses for their
    /// bespoke [SavedProperty] counter fields (PenNib.AttacksPlayed,
    /// Girya.TimesLifted, etc -- see phase1-decomp.md section 4). This
    /// covers every relic with a visible counter, not just a hardcoded list --
    /// plus the counter-less once-per-combat latches, see
    /// <see cref="SafeRelicCounter"/>.
    /// </summary>
    public static Dictionary<string, object?> SerializeRelic(RelicModel relic)
    {
        try
        {
            return new Dictionary<string, object?>
            {
                ["id"] = relic.Id.Entry,
                ["name"] = relic.Title.GetFormattedText(),
                ["description"] = relic.DynamicDescription.GetFormattedText(),
                ["rarity"] = relic.Rarity.ToString(),
                ["counter"] = SafeRelicCounter(relic),
                ["stack_count"] = relic.StackCount,
                ["is_wax"] = relic.IsWax,
                ["is_melted"] = relic.IsMelted,
                // The icon's state (`RelicModel.Status`): Active pulses while
                // an effect is pending (Venerable Tea Set's +2 Energy),
                // Disabled greys out a used-up relic. Same key and lowercase
                // values as the host's (RunSimulator.cs, GH #1882/#1923).
                ["status"] = relic.Status.ToString().ToLowerInvariant(),
            };
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing relic: {ex.Message}");
            return new Dictionary<string, object?> { ["error"] = "relic_serialization_failed" };
        }
    }

    public static Dictionary<string, object?> SerializePotionSlot(PotionModel? potion, int slot)
    {
        if (potion == null)
        {
            return new Dictionary<string, object?> { ["slot"] = slot, ["empty"] = true };
        }

        try
        {
            TargetType targetType = potion.TargetType;
            return new Dictionary<string, object?>
            {
                ["slot"] = slot,
                ["empty"] = false,
                ["id"] = potion.Id.Entry,
                ["name"] = potion.Title.GetFormattedText(),
                ["description"] = potion.DynamicDescription.GetFormattedText(),
                ["rarity"] = potion.Rarity.ToString(),
                ["usage"] = potion.Usage.ToString(),
                ["can_use"] = potion.Usage != PotionUsage.Automatic,
                ["target_type"] = targetType.ToString(),
                ["requires_target"] = targetType == TargetType.AnyEnemy,
            };
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing potion at slot {slot}: {ex.Message}");
            return new Dictionary<string, object?> { ["slot"] = slot, ["error"] = "potion_serialization_failed" };
        }
    }

    // ----------------------------------------------------------------
    // Powers / intents / creatures
    // ----------------------------------------------------------------

    /// <summary>
    /// A power's DynamicVar bag as name -> BaseValue. Kept identical on purpose
    /// to <c>RunSimulator.PowerVars</c> so the two arms hand the shared
    /// <c>sts2_hint.adapter._POWER_VAR_TO_ENGINE_FIELD</c> table the same shape.
    ///
    /// <c>BaseValue</c>, not <c>IntValue</c>: the accumulators the reconstruction
    /// needs (CrimsonMantle/Inferno <c>SelfDamage</c>) are stored there, and
    /// that is the field the headless twin reads.
    ///
    /// Returns null rather than an empty dict when there is nothing to say, and
    /// swallows any per-power failure — a missing var bag is a lost fidelity
    /// nicety, never a reason to drop the whole power.
    /// </summary>
    /// <summary>The creature's slot in its encounter's slot order (GH #1838): the order
    /// <c>SortEnemiesBySlotName</c> keeps the board in. A summon takes the first free
    /// slot, which a removed corpse's can be, so creation order alone cannot place a
    /// corpse among the living. Null without a named slot.</summary>
    private static int? SlotIndex(Creature c, EncounterModel? encounter = null)
    {
        try
        {
            // A removed corpse has left its combat state: the caller names the fight's.
            var slots = (c.CombatState?.Encounter ?? encounter)?.Slots;
            if (slots == null || string.IsNullOrEmpty(c.SlotName)) return null;
            for (int i = 0; i < slots.Count; i++) if (slots[i] == c.SlotName) return i;
        }
        catch (Exception) { }
        return null;
    }

    private static Dictionary<string, object?>? PowerVars(PowerModel power)
    {
        try
        {
            var vars = power.DynamicVars?.Values;
            if (vars == null) return null;
            var d = new Dictionary<string, object?>();
            foreach (var dv in vars)
                d[dv.Name] = (int)dv.BaseValue;
            // Skittish blocks once a turn and keeps whether it did in private
            // data, behind a public getter; a rebuilt board let it block a
            // second time (GH #989). Not a DynamicVar, but carried as one.
            if (power.GetType().Name == "SkittishPower"
                && power.GetType().GetProperty("HasGainedBlockThisTurn")?.GetValue(power) is bool gained)
                d["HasGainedBlockThisTurn"] = gained ? 1 : 0;
            // Surrounded's Facing (Right 0, Left 1) is a public getter, not a
            // DynamicVar: which crab arm is behind a player. Ours can be read
            // off the arms' intents; a teammate's cannot (GH #989).
            if (power.GetType().Name == "SurroundedPower"
                && power.GetType().GetProperty("Facing")?.GetValue(power) is System.Enum facing)
                d["Facing"] = Convert.ToInt32(facing, System.Globalization.CultureInfo.InvariantCulture);
            // Possess Strength / Speed keep what they stole in private data and
            // give it back on death; the engine counts it on `counter` (GH #1836).
            string? stolenField = power.GetType().Name switch
            {
                "PossessStrengthPower" => "stolenStrength",
                "PossessSpeedPower" => "stolenDexterity",
                _ => null,
            };
            if (stolenField != null
                && typeof(PowerModel)
                    .GetField("_internalData", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                    ?.GetValue(power) is object data
                && data.GetType()
                    .GetField(stolenField, System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                    ?.GetValue(data) is System.Collections.IDictionary stolen)
            {
                decimal total = 0m;
                foreach (System.Collections.DictionaryEntry e in stolen)
                    total += e.Value is decimal v ? v : 0m;
                d["Stolen"] = (int)(-total);
            }
            // Test Subject's MULTI_CLAW grows a hit per use in private monster
            // data (`_extraMultiClawCount`); the engine keeps the count on
            // Painful Stabs (the power lives exactly as long as the MULTI_CLAW
            // form). Same var as RunSimulator.PowerVars (GH #1897): without
            // it a rebuilt Test Subject fight read 0 claws.
            if (power.GetType().Name == "PainfulStabsPower"
                && power.Owner?.Monster is object subject
                && subject.GetType().Name == "TestSubject"
                && subject.GetType()
                    .GetField("_extraMultiClawCount", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                    ?.GetValue(subject) is int extraClaws)
                d["ExtraMultiClawCount"] = extraClaws;
            return d.Count > 0 ? d : null;
        }
        catch { return null; }
    }

    /// <summary>
    /// Monsters whose cross-decision AI state lives in a PRIVATE field on the
    /// mutable <see cref="MonsterModel"/> — kept identical on purpose to
    /// <c>RunSimulator.AppendMonsterHiddenState</c> so both producers disclose
    /// the same allowlist under the same field names.
    ///
    /// - <c>Fabricator._lastSpawned</c> (Fabricator.cs:37): the bot kind
    ///   excluded from the next SpawnBot pool; unrecoverable from the wire
    ///   once that bot died (the max-uid inference the engine falls back to).
    /// - <c>KnowledgeDemon._curseOfKnowledgeCounter</c> (KnowledgeDemon.cs:66):
    ///   indexes the curse card set and the Disintegration 6/7/8 damage table
    ///   and gates CURSE_OF_KNOWLEDGE re-entry — the DISINTEGRATION
    ///   off-by-one when rebuilt at 0.
    /// </summary>
    private static readonly System.Reflection.FieldInfo? FabricatorLastSpawnedField =
        MonsterField("Fabricator", "_lastSpawned");

    private static readonly System.Reflection.FieldInfo? KnowledgeDemonCurseCounterField =
        MonsterField("KnowledgeDemon", "_curseOfKnowledgeCounter");

    private static System.Reflection.FieldInfo? MonsterField(string typeName, string fieldName)
    {
        try
        {
            var t = typeof(MonsterModel).Assembly.GetType(
                "MegaCrit.Sts2.Core.Models.Monsters." + typeName);
            return t?.GetField(
                fieldName,
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        }
        catch { return null; }
    }

    /// <summary>
    /// Appends the allowlisted private-AI-state fields for this monster to an
    /// already-built creature dict. Quiet for monsters not on the allowlist
    /// and for a Fabricator that has not spawned yet (absent field ==
    /// "nothing to disclose"). Wire shape: <c>fabricator_last_spawned</c> =
    /// the spawned bot's canonical <c>MonsterModel.Id.Entry</c>
    /// (e.g. <c>"ZAPBOT"</c>); <c>curse_of_knowledge_counter</c> = raw int.
    /// </summary>
    private static void AppendMonsterHiddenState(Dictionary<string, object?> d, MonsterModel? m)
    {
        if (m == null) return;
        try
        {
            if (FabricatorLastSpawnedField?.DeclaringType?.IsInstanceOfType(m) == true
                && FabricatorLastSpawnedField.GetValue(m) is MonsterModel last)
                d["fabricator_last_spawned"] = last.Id.Entry;
            if (KnowledgeDemonCurseCounterField?.DeclaringType?.IsInstanceOfType(m) == true
                && KnowledgeDemonCurseCounterField.GetValue(m) is int curse)
                d["curse_of_knowledge_counter"] = curse;
        }
        catch { }
        AppendMoveMachineState(d, m);
    }

    // The move machine's private flags (#1181), looked up once. Same names in
    // v0.107.1 and v0.111.0 (MonsterMoveStateMachine.cs:14, MoveState.cs:13).
    // The machine and move types are reached through MonsterModel's own
    // property types, so no game namespace is named here.
    private static readonly System.Reflection.FieldInfo? PerformedFirstMoveField =
        typeof(MonsterModel).GetProperty("MoveStateMachine")?.PropertyType.GetField(
            "_performedFirstMove",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);

    private static readonly System.Reflection.FieldInfo? MovePerformedField =
        typeof(MonsterModel).GetProperty("NextMove")?.PropertyType.GetField(
            "_performedAtLeastOnce",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);

    /// <summary>
    /// The move machine's state the next roll reads and <c>move_state</c>
    /// cannot carry (#1181), as <c>ai</c>: <c>log</c> = the ids of
    /// <c>MonsterMoveStateMachine.StateLog</c> (moves logged when rolled, the
    /// initial one at construction; RandomBranchState's repeat rules and
    /// cooldowns read it), <c>performed_first_move</c> = its
    /// <c>_performedFirstMove</c>, <c>performed</c> = the current
    /// <c>MoveState._performedAtLeastOnce</c>, and for a synthetic stun
    /// <c>forced_next</c> = the move it resumes. The engine restores its own log
    /// from these. Kept identical in RunSimulator and SimStateExtractor.
    /// </summary>
    private static void AppendMoveMachineState(Dictionary<string, object?> d, MonsterModel m)
    {
        try
        {
            var sm = m.MoveStateMachine;
            if (sm == null) return;
            var ai = new Dictionary<string, object?>
            {
                ["log"] = sm.StateLog.Select(s => s.Id).ToList(),
            };
            if (PerformedFirstMoveField?.GetValue(sm) is bool first)
                ai["performed_first_move"] = first;
            if (m.NextMove != null && MovePerformedField?.GetValue(m.NextMove) is bool performed)
                ai["performed"] = performed;
            // A synthetic state (Creature.StunInternal's "STUNNED", outside
            // the machine's States) resumes its FollowUpStateId: the move
            // the stun interrupted.
            if (m.NextMove != null && !sm.States.ContainsKey(m.NextMove.Id)
                && !string.IsNullOrEmpty(m.NextMove.FollowUpStateId))
                ai["forced_next"] = m.NextMove.FollowUpStateId;
            d["ai"] = ai;
        }
        catch { }
    }

    // `ImitationLearningPower.PlayerTarget`, looked up once. Reflection, since
    // the type exists only from v0.111.0 and the mod builds against both.
    private static System.Reflection.PropertyInfo? _imitationTargetProp;

    /// <summary>
    /// The <c>net_id</c> of the player an <c>ImitationLearningPower</c> copies,
    /// or null for every other power (and while its target is unset, when the
    /// getter throws).
    /// </summary>
    private static ulong? ImitationLearningTarget(PowerModel power)
    {
        var type = power.GetType();
        if (type.Name != "ImitationLearningPower")
            return null;
        try
        {
            _imitationTargetProp ??= type.GetProperty("PlayerTarget");
            return (_imitationTargetProp?.GetValue(power) as Player)?.NetId;
        }
        catch { return null; }
    }

    public static Dictionary<string, object?> SerializePower(PowerModel power)
    {
        try
        {
            string description = "";
            try { description = power.DumbHoverTip.Description; } catch { }

            var d = new Dictionary<string, object?>
            {
                ["id"] = power.Id.Entry,
                ["name"] = power.Title.GetFormattedText(),
                ["amount"] = power.Amount,
                // `Amount` is not always the number the power runs on.
                // WitheringPresence's `Amount` is the static cycle length while
                // `DisplayAmount` is the live cards-left counter, so a mirror
                // rebuilt from `Amount` alone restarts every countdown at full.
                ["display_amount"] = power.DisplayAmount,
                // ...and neither number sees a per-instance accumulator, which
                // lives in a DynamicVar. CrimsonMantle's `Amount` is the block
                // it grants; the damage it deals you each turn is `SelfDamage`,
                // bumped once per copy played. Without this the engine rebuilds
                // it at zero and skips that damage entirely. `PowerVars` in
                // `RunSimulator` is the twin of this — keep them in step.
                ["vars"] = PowerVars(power),
                ["type"] = power.Type.ToString(),
                ["description"] = description,
            };
            // Co-op: the player who applied it, as the `net_id` the board
            // names players by. A teammate's Flanking, Knockdown and Tag Team
            // help everyone but them (GH #1004). Absent when no player did.
            ulong? applier = null;
            try { applier = power.Applier?.Player?.NetId; } catch { }
            if (applier != null)
                d["applier"] = applier.Value.ToString(System.Globalization.CultureInfo.InvariantCulture);
            // Co-op: the teammate a v0.111.0 ImitationLearningPower copies
            // (`PlayerTarget`, GH #992), which its `applier` (its own holder)
            // does not name. Only that power; see `ImitationLearningTarget`.
            ulong? playerTarget = ImitationLearningTarget(power);
            if (playerTarget != null)
                d["player_target"] = playerTarget.Value.ToString(System.Globalization.CultureInfo.InvariantCulture);
            // Co-op: the player an instanced monster power belongs to
            // (`PowerModel.Target`). The Insatiable puts one SandpitPower per
            // player on itself and Aeonglass one WitheringPresence, each bound
            // to its player by `Target`; Frantic Escape raises only the
            // Sandpit whose `Target` is its owner. Their `applier` is the
            // monster, so without this every instance read as ours and the
            // teammate's countdown ran out on us (GH #1813). Absent when the
            // power targets no player.
            ulong? target = null;
            try { target = power.Target?.Player?.NetId; } catch { }
            if (target != null)
                d["target"] = target.Value.ToString(System.Globalization.CultureInfo.InvariantCulture);
            return d;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing power: {ex.Message}");
            return new Dictionary<string, object?> { ["error"] = "power_serialization_failed" };
        }
    }

    /// <summary>
    /// Full multi-intent serialization (fixes phase1-current.md gap #7/#8:
    /// the old code only ever looked at Intents[0] and only computed
    /// damage/hits for AttackIntent). Every intent in the move -- attack,
    /// buff, debuff, etc -- is emitted; non-attack intents get the engine's
    /// own rendered label/description text (via the public
    /// AbstractIntent.GetHoverTip) instead of a bare type string.
    /// </summary>
    public static Dictionary<string, object?> SerializeIntent(AbstractIntent intent, Creature owner, IEnumerable<Creature> targets)
    {
        var data = new Dictionary<string, object?>
        {
            ["kind"] = intent.GetType().Name,
            ["intent_type"] = intent.IntentType.ToString(),
        };

        try
        {
            var tip = intent.GetHoverTip(targets, owner);
            data["title"] = tip.Title;
            data["description"] = tip.Description;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error getting intent hover tip: {ex.Message}");
        }

        if (intent is AttackIntent attackIntent)
        {
            try
            {
                int damage = attackIntent.GetSingleDamage(targets, owner);
                int hits = attackIntent.Repeats > 0 ? attackIntent.Repeats : 1;
                data["damage"] = damage;
                data["hits"] = hits;
                data["total_damage"] = damage * hits;
            }
            catch (Exception ex)
            {
                Logger.Log($"[SimStateExtractor] Error computing intent damage: {ex.Message}");
            }
        }

        return data;
    }

    /// <summary>
    /// Serializes a Creature (player, enemy, or ally/pet). Intents/move
    /// history are only emitted for monster-backed creatures (enemies,
    /// Osty-style pets when they have a telegraphed move).
    /// </summary>
    public static Dictionary<string, object?> SerializeCreature(Creature creature, bool includeIntents = true)
    {
        var data = new Dictionary<string, object?>
        {
            ["id"] = SafeCreatureId(creature),
            // The creature's id within this combat: what the combat log's rows
            // name it by (`uid`), so a replay can find a target C# has since
            // dropped from its enemy list.
            ["combat_id"] = creature.CombatId,
            ["name"] = SafeString(() => creature.Name) ?? "UNKNOWN",
            ["side"] = creature.Side.ToString(),
            ["is_player"] = creature.IsPlayer,
            ["is_monster"] = creature.IsMonster,
            ["is_alive"] = creature.IsAlive,
            ["is_hittable"] = SafeBool(() => creature.IsHittable),
            ["hp"] = creature.CurrentHp,
            ["max_hp"] = creature.MaxHp,
            ["block"] = creature.Block,
            ["slot_name"] = creature.SlotName,
            ["slot"] = SlotIndex(creature),
        };

        var powers = new List<Dictionary<string, object?>>();
        try
        {
            foreach (PowerModel power in creature.Powers)
                powers.Add(SerializePower(power));
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing powers: {ex.Message}");
        }
        data["powers"] = powers;

        if (includeIntents && creature.IsMonster && creature.Monster != null)
        {
            var intents = new List<Dictionary<string, object?>>();
            try
            {
                var nextMove = creature.Monster.NextMove;
                data["next_move_id"] = nextMove?.Id;
                if (nextMove?.Intents != null)
                {
                    IEnumerable<Creature> targets = creature.CombatState?.GetOpponentsOf(creature)
                        ?? Array.Empty<Creature>();
                    foreach (AbstractIntent intent in nextMove.Intents)
                        intents.Add(SerializeIntent(intent, creature, targets));
                }
            }
            catch (Exception ex)
            {
                Logger.Log($"[SimStateExtractor] Error serializing intents: {ex.Message}");
            }
            data["intents"] = intents;
            data["move_history"] = SerializeMoveHistory(creature);
        }

        // Allowlisted private AI state (Fabricator._lastSpawned, KnowledgeDemon
        // curse counter) — deliberately OUTSIDE the includeIntents gate: the
        // hidden counters are state, not telegraphing, and must survive any
        // intent-less serialization path. See AppendMonsterHiddenState.
        if (creature.IsMonster)
            AppendMonsterHiddenState(data, creature.Monster);

        return data;
    }

    private static string SafeCreatureId(Creature creature)
    {
        try
        {
            if (creature.IsMonster && creature.Monster != null)
                return creature.Monster.Id.Entry;
            if (creature.IsPlayer && creature.Player != null)
                return creature.Player.Character.Id.Entry;
        }
        catch { }
        return "UNKNOWN";
    }

    /// <summary>
    /// Last few move IDs this monster has actually performed, from the
    /// live combat history (CombatManager.Instance.History) -- cheap
    /// (bounded by one combat's entry count) and answers "has this monster
    /// used this move before" without any reflection (fixes
    /// phase1-current.md gap #17).
    /// </summary>
    private static List<string> SerializeMoveHistory(Creature enemyCreature, int maxEntries = 5)
    {
        var result = new List<string>();
        try
        {
            MonsterModel? monster = enemyCreature.Monster;
            if (monster == null)
                return result;

            var history = CombatManager.Instance?.History;
            if (history == null)
                return result;

            List<string> moveIds = history.Entries
                .OfType<MonsterPerformedMoveEntry>()
                .Where(e => e.Monster == monster)
                .Select(e => e.Move.Id)
                .ToList();

            int start = Math.Max(0, moveIds.Count - maxEntries);
            result = moveIds.Skip(start).ToList();
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing move history: {ex.Message}");
        }
        return result;
    }

    // ----------------------------------------------------------------
    // Orbs (Defect) / pets (Necrobinder Osty and friends)
    // ----------------------------------------------------------------

    public static List<Dictionary<string, object?>> SerializeOrbs(Player player, out int capacity)
    {
        var orbs = new List<Dictionary<string, object?>>();
        capacity = 0;
        try
        {
            OrbQueue? queue = player.PlayerCombatState?.OrbQueue;
            if (queue == null)
                return orbs;

            capacity = queue.Capacity;
            int index = 0;
            foreach (OrbModel orb in queue.Orbs)
            {
                orbs.Add(new Dictionary<string, object?>
                {
                    ["index"] = index,
                    ["id"] = orb.Id.Entry,
                    ["name"] = orb.Title.GetFormattedText(),
                    ["passive_value"] = orb.PassiveVal,
                    ["evoke_value"] = orb.EvokeVal,
                });
                index++;
            }
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing orbs: {ex.Message}");
        }
        return orbs;
    }

    public static List<Dictionary<string, object?>> SerializePets(Player player)
    {
        var pets = new List<Dictionary<string, object?>>();
        try
        {
            IReadOnlyList<Creature>? list = player.PlayerCombatState?.Pets;
            if (list == null)
                return pets;

            foreach (Creature pet in list)
                pets.Add(SerializeCreature(pet));
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing pets: {ex.Message}");
        }
        return pets;
    }

    // ----------------------------------------------------------------
    // Map graph -- called once per run-level screen (map_select's handler
    // plus ApplyEnvelope's MapCarryingTypes), never per combat decision.
    // ----------------------------------------------------------------

    public static Dictionary<string, object?> SerializeMapGraph(RunState runState)
    {
        var data = new Dictionary<string, object?>();
        try
        {
            ActMap map = runState.Map;

            var nodes = new List<Dictionary<string, object?>>();
            foreach (MapPoint mp in map.GetAllMapPoints())
            {
                var children = mp.Children
                    .Select(c => (object?)new Dictionary<string, object?> { ["col"] = c.coord.col, ["row"] = c.coord.row })
                    .ToList();
                nodes.Add(new Dictionary<string, object?>
                {
                    ["col"] = mp.coord.col,
                    ["row"] = mp.coord.row,
                    ["type"] = mp.PointType.ToString(),
                    ["children"] = children,
                });
            }

            MapCoord? current = runState.CurrentMapCoord;
            data["row_count"] = map.GetRowCount();
            data["col_count"] = map.GetColumnCount();
            data["current"] = current.HasValue
                ? new Dictionary<string, object?> { ["col"] = current.Value.col, ["row"] = current.Value.row }
                : null;

            try
            {
                MapPoint boss = map.BossMapPoint;
                var bossNode = new Dictionary<string, object?> { ["col"] = boss.coord.col, ["row"] = boss.coord.row };
                // The boss's IDENTITY, not just where its node sits. The PPO
                // encoder reads this into a categorical (`ppo/mapfeat.rs::
                // boss_id_of` -> the state token's boss slot) so deck-shaping
                // advice can condition on the fight it is preparing for.
                // Without it the sim lane sees the boss and the live lane does
                // not, and the feature is dead in the only place it matters.
                // Resolved separately so a failure here still ships the coord.
                try
                {
                    string? bossIdEntry = runState.Act?.BossEncounter?.Id?.Entry;
                    if (!string.IsNullOrEmpty(bossIdEntry))
                        bossNode["id"] = bossIdEntry;
                }
                catch (Exception ex)
                {
                    Logger.Log($"[SimStateExtractor] Error resolving boss encounter id: {ex.Message}");
                }
                data["boss"] = bossNode;
            }
            catch (Exception ex)
            {
                Logger.Log($"[SimStateExtractor] Error resolving boss map point: {ex.Message}");
                data["boss"] = null;
            }

            data["visited"] = runState.VisitedMapCoords
                .Select(c => (object?)new Dictionary<string, object?> { ["col"] = c.col, ["row"] = c.row })
                .ToList();
            data["nodes"] = nodes;
        }
        catch (Exception ex)
        {
            Logger.Log($"[SimStateExtractor] Error serializing map graph: {ex.Message}");
            data["error"] = "map_graph_serialization_failed";
        }
        return data;
    }
}
