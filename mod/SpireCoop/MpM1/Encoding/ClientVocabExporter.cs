// ClientVocabExporter.cs -- automatic in-game vocab.json + catalog.json exporter for SpireCoop.
//
// Exports vocab.json and catalog.json directly from the player's own running legal copy of
// Slay the Spire 2 (ModelDb + LocManager) into the configured SpireCoop vocab directory
// (default: %LOCALAPPDATA%\SpireCoop\vocab on Windows, ~/Library/Application Support/SpireCoop/vocab
// on macOS). This removes any end-user requirement for .NET 9 SDK, upstream SpireNet, or SpireHost.
//
// 100% pure managed MSIL: zero external processes, zero P/Invoke, zero bundled game assets.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.CardPools;
using SpireHost.Obs.Vocab;
using Sts2AiMp.Mod.Entry;

namespace Sts2AiMp.Mod.Encoding;

internal static class ClientVocabExporter
{
    public const string SeedFileName = "vocab_seed.json";
    private const int CatalogMaxUpgradeLevel = 3;

    /// <summary>
    /// Ensures <c>vocab.json</c> and <c>catalog.json</c> exist in <paramref name="vocabDir"/> and
    /// match the live <c>sts2.dll</c> build (and <c>vocab_seed.json</c> ID ordering when present).
    /// Returns true when files are ready on disk, false if the game's ModelDb/LocManager is not
    /// initialized yet (caller can retry on a later main-menu tick).
    /// </summary>
    public static bool EnsureExported(string vocabDir, out string? statusMessage)
    {
        statusMessage = null;
        string vocabPath = Path.Combine(vocabDir, "vocab.json");
        string catalogPath = Path.Combine(vocabDir, "catalog.json");
        string seedPath = Path.Combine(vocabDir, SeedFileName);
        string liveSha = ClientObsEncoder.ComputeLiveSts2Sha256();

        // Fast path: both files exist, match current game build, and respect vocab_seed.json if present.
        if (File.Exists(vocabPath) && File.Exists(catalogPath))
        {
            try
            {
                VocabSet existing = VocabSet.FromJson(CanonicalJson.ParseFile(vocabPath));
                bool buildOk = string.IsNullOrEmpty(liveSha)
                    || string.IsNullOrEmpty(existing.Sts2Sha256)
                    || ClientObsEncoder.IsSameGameBuild(existing.Sts2Sha256, liveSha);
                bool seedOk = !File.Exists(seedPath) || IsCompatibleWithSeed(existing, seedPath);
                if (buildOk && seedOk && MatchesCatalog(existing, CanonicalJson.ParseFile(catalogPath)))
                {
                    return true;
                }
            }
            catch
            {
                // Corrupt or unreadable existing vocab -> fall through to clean re-export.
            }
        }

        if (!IsGameDataReady())
        {
            statusMessage = "Waiting for ModelDb/LocManager to finish initializing before exporting vocab.json";
            return false;
        }

        try
        {
            Directory.CreateDirectory(vocabDir);
            VocabSet? mergeBase = TryLoadMergeBase(seedPath, vocabPath);
            VocabSet vocab;
            if (mergeBase != null)
            {
                vocab = VocabExport.Merge(mergeBase, liveSha, out List<string> changes);
                ModLog.Info(
                    $"[VocabExport] Merged live game into base vocab (v{vocab.VocabVersion}, changes={changes.Count}, sha={liveSha}).");
            }
            else
            {
                vocab = VocabExport.BuildFresh(liveSha);
                ModLog.Info($"[VocabExport] Built fresh vocab from live game (v{vocab.VocabVersion}, sha={liveSha}).");
            }

            vocab.GameVersion = DetectGameVersion(vocab.GameVersion);
            vocab.Raw = null;
            vocab.Seal();

            JObj catalog = BuildClientCatalog(vocab);

            // Write catalog.json before vocab.json so an external launcher polling vocab.json
            // never observes a fresh vocab paired with a stale catalog.
            WriteAtomicUtf8(catalogPath, CanonicalJson.Pretty(catalog));
            WriteAtomicUtf8(vocabPath, CanonicalJson.Pretty(vocab.ToJson()));
            statusMessage = $"Auto-exported vocab.json (hash={vocab.Hash}) and catalog.json to '{vocabDir}'";
            ModLog.Info($"[VocabExport] {statusMessage}");
            return true;
        }
        catch (Exception ex)
        {
            statusMessage = $"In-game vocab auto-export failed: {ex.Message}";
            ModLog.Error($"[VocabExport] {ex}");
            return false;
        }
    }

    internal static bool MatchesCatalog(VocabSet vocab, object? raw) =>
        raw is JObj catalog && catalog.GetValueOrDefault("vocab_hash") is long hash && hash == vocab.Hash;

    private static bool IsGameDataReady()
    {
        try
        {
            if (LocManager.Instance?._tables == null || LocManager.Instance._tables.Count == 0)
            {
                return false;
            }
            return ModelDb.All != null && ModelDb.All.Any();
        }
        catch
        {
            return false;
        }
    }

    private static VocabSet? TryLoadMergeBase(string seedPath, string vocabPath)
    {
        if (File.Exists(seedPath))
        {
            try
            {
                VocabSet seed = VocabSet.FromJson(CanonicalJson.ParseFile(seedPath));
                if (!seed.Categories.Any()) throw new InvalidDataException("Empty seed");
                return seed;
            }
            catch (Exception ex)
            {
                throw new InvalidDataException($"Unreadable {SeedFileName}. Restart the AI launcher to repair it.", ex);
            }
        }
        if (File.Exists(vocabPath))
        {
            try
            {
                return VocabSet.FromJson(CanonicalJson.ParseFile(vocabPath));
            }
            catch
            {
                return null;
            }
        }
        return null;
    }

    internal static bool IsCompatibleWithSeed(VocabSet existing, string seedPath)
    {
        try
        {
            VocabSet seed = VocabSet.FromJson(CanonicalJson.ParseFile(seedPath));
            if (!seed.Categories.Any()) return false;
            foreach (VocabSet.Category sc in seed.Categories)
            {
                if (!existing.Has(sc.Name))
                {
                    return false;
                }
                VocabSet.Category ec = existing[sc.Name];
                if (ec.Entries.Count < sc.Entries.Count)
                {
                    return false;
                }
                for (int i = 0; i < sc.Entries.Count; i++)
                {
                    if (!string.Equals(ec.Entries[i], sc.Entries[i], StringComparison.Ordinal))
                    {
                        return false;
                    }
                }
            }
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static string DetectGameVersion(string fallback)
    {
        try
        {
            string? exeDir = Path.GetDirectoryName(typeof(ModelDb).Assembly.Location);
            if (!string.IsNullOrEmpty(exeDir))
            {
                string? parent = Directory.GetParent(exeDir)?.FullName;
                foreach (string? dir in new[] { parent, exeDir })
                {
                    if (string.IsNullOrEmpty(dir))
                    {
                        continue;
                    }
                    string relPath = Path.Combine(dir, "release_info.json");
                    if (File.Exists(relPath) && CanonicalJson.ParseFile(relPath) is JObj relObj
                        && relObj.GetValueOrDefault("version") is string ver && !string.IsNullOrWhiteSpace(ver))
                    {
                        return ver;
                    }
                }
            }
        }
        catch
        {
            // Fall through to fallback version.
        }
        return string.IsNullOrWhiteSpace(fallback) ? SpireHost.Boot.GameAssemblies.PinnedVersion : fallback;
    }

    private static void WriteAtomicUtf8(string path, string content)
    {
        string tmp = path + ".tmp";
        File.WriteAllText(tmp, content, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        File.Move(tmp, path, overwrite: true);
    }

    // ---------------------------------------------------------------------------------- catalog builder (no RunState)

    private static JObj BuildClientCatalog(VocabSet vocab)
    {
        var templates = new Templates();
        var cards = CollectCardsNoRun(templates);
        var hpByMonster = CollectMonsterHpNoRun();

        var cats = new JObj
        {
            ["card"] = ByVocab(vocab, "card", entry => cards.TryGetValue(entry, out List<object?>? l) ? l : null),
            ["relic"] = ByModel(vocab, "relic", "RELIC", m => BuildRelic((RelicModel)m, templates)),
            ["potion"] = ByModel(vocab, "potion", "POTION", m => BuildPotion((PotionModel)m, templates)),
            ["power"] = ByModel(vocab, "power", "POWER", m => BuildPower((PowerModel)m, templates)),
            ["monster"] = ByModel(vocab, "monster", "MONSTER", m => BuildMonster((MonsterModel)m, hpByMonster)),
            ["encounter"] = ByModel(vocab, "encounter", "ENCOUNTER", m => BuildEncounter((EncounterModel)m)),
            ["event"] = ByModel(vocab, "event", "EVENT", m => BuildEvent((EventModel)m)),
            ["enchantment"] = ByModel(vocab, "enchantment", "ENCHANTMENT", m => BuildEnchantment((EnchantmentModel)m, templates)),
            ["affliction"] = ByModel(vocab, "affliction", "AFFLICTION", m => BuildAffliction((AfflictionModel)m, templates)),
            ["act"] = ByModel(vocab, "act", "ACT", m => BuildAct((ActModel)m)),
            ["character"] = ByModel(vocab, "character", "CHARACTER", m => BuildCharacter((CharacterModel)m)),
            ["orb"] = ByModel(vocab, "orb", "ORB", m => new JObj
            {
                ["printed_vars"] = Names(templates.PrintedVars(m)),
                ["text"] = Templates.Exists("orbs", m.Id.Entry + ".smartDescription")
                    ? Templates.Raw("orbs", m.Id.Entry + ".smartDescription")
                    : Templates.Raw("orbs", m.Id.Entry + ".description"),
            }),
        };

        var varCat = new JObj();
        VocabSet.Category vn = vocab["var_name"];
        for (int i = 2; i < vn.Count; i++)
        {
            if (vn.Meta != null && vn.Meta.TryGetValue(vn.Entries[i], out object? meta) && meta is JObj mo)
            {
                varCat[i.ToString()] = mo;
            }
        }
        cats["var_name"] = varCat;

        return new JObj
        {
            ["schema"] = 1L,
            ["game_version"] = vocab.GameVersion,
            ["vocab_hash"] = (long)vocab.Hash,
            ["vocab_version"] = (long)vocab.VocabVersion,
            ["categories"] = cats,
        };
    }

    private static Dictionary<string, (int min, int max)> CollectMonsterHpNoRun()
    {
        var dst = new Dictionary<string, (int min, int max)>(StringComparer.Ordinal);
        foreach (AbstractModel m in ModelDb.All.Where(x => x.Id.Category == "MONSTER" && !VocabExport.IsMock(x)))
        {
            var mm = (MonsterModel)m;
            try
            {
                dst[m.Id.Entry] = (mm.MinInitialHp, mm.MaxInitialHp);
            }
            catch
            {
                dst[m.Id.Entry] = (0, 0);
            }
        }
        return dst;
    }

    private static Dictionary<string, List<object?>> CollectCardsNoRun(Templates templates)
    {
        var cards = new Dictionary<string, List<object?>>(StringComparer.Ordinal);
        foreach (AbstractModel m in ModelDb.All
            .Where(x => x.Id.Category == "CARD" && !VocabExport.IsMock(x))
            .OrderBy(x => x.Id.Entry, StringComparer.Ordinal))
        {
            var canonical = (CardModel)m;
            var levels = new List<object?> { CardRecord(canonical, canonical, 0, templates) };
            int max = Math.Min(canonical.MaxUpgradeLevel, CatalogMaxUpgradeLevel);
            if (max > 0)
            {
                try
                {
                    CardModel copy = (CardModel)canonical.MutableClone();
                    for (int lv = 1; lv <= max && copy.IsUpgradable; lv++)
                    {
                        copy.UpgradeInternal();
                        copy.FinalizeUpgradeInternal();
                        levels.Add(CardRecord(canonical, copy, lv, templates));
                    }
                }
                catch
                {
                    // Cards whose upgrade requires an active combat/run context keep computed levels.
                }
            }
            cards[m.Id.Entry] = levels;
        }
        return cards;
    }

    private static JObj CardRecord(CardModel canonical, CardModel c, int level, Templates templates)
    {
        var o = new JObj
        {
            ["type"] = c.Type.ToString(),
            ["rarity"] = c.Rarity.ToString(),
            ["pool"] = SafePool(canonical),
            ["character"] = PoolCharacter(SafePoolModel(canonical)),
            ["target_type"] = c.TargetType.ToString(),
            ["energy_cost"] = (long)c.EnergyCost.GetWithModifiers(CostModifiers.None),
            ["costs_x"] = c.EnergyCost.CostsX,
            ["star_cost"] = (long)c.CurrentStarCost,
            ["star_x"] = c.HasStarCostX,
            ["keywords"] = Names(c.GetKeywordsWithSources(KeywordSources.Local).OrderBy(k => (int)k).Select(k => k.ToString())),
            ["tags"] = Names(c.Tags.OrderBy(k => (int)k).Select(k => k.ToString())),
            ["multiplayer_constraint"] = c.MultiplayerConstraint.ToString(),
            ["max_upgrade_level"] = (long)c.MaxUpgradeLevel,
            ["orb_evoke_type"] = c.OrbEvokeType.ToString(),
            ["gains_block"] = c.GainsBlock,
            ["can_be_generated_in_combat"] = c.CanBeGeneratedInCombat,
            ["is_basic_strike_or_defend"] = c.IsBasicStrikeOrDefend,
            ["has_turn_end_in_hand_effect"] = c.HasTurnEndInHandEffect,
            ["level"] = (long)level,
        };
        string[] printed = templates.PrintedVars(canonical);
        o["printed_vars"] = Names(printed);
        o["vars"] = VarsRecord(c.DynamicVars, printed);
        if (level == 0)
        {
            o["text"] = Templates.Raw("cards", canonical.Id.Entry + ".description");
        }
        return o;
    }

    private static List<object?> Names(IEnumerable<string> names)
    {
        var l = new List<object?>();
        foreach (string n in names)
        {
            l.Add(n);
        }
        return l;
    }

    private static JObj VarsRecord(DynamicVarSet? set, string[] printed)
    {
        var o = new JObj();
        if (set == null)
        {
            return o;
        }
        foreach (string k in set.Keys.OrderBy(x => x, StringComparer.Ordinal))
        {
            DynamicVar v = set[k];
            if (v is BoolVar || v is StringVar)
            {
                continue;
            }
            decimal b = v.BaseValue;
            object val = decimal.Truncate(b) == b ? (object)(long)b : (double)b;
            o[k] = new JObj
            {
                ["base"] = val,
                ["printed"] = Array.IndexOf(printed, k) >= 0,
                ["var_class"] = VocabExport.VarMeta(v)["var_class"],
            };
        }
        return o;
    }

    private static CardPoolModel? SafePoolModel(CardModel c)
    {
        foreach (CardPoolModel p in ModelDb.AllCardPools)
        {
            if (p.AllCardIds.Contains(c.Id))
            {
                return p;
            }
        }
        return null;
    }

    private static string? SafePool(CardModel c) => SafePoolModel(c)?.Id.Entry;

    private static string? PoolCharacter(AbstractModel? pool)
    {
        if (pool == null)
        {
            return null;
        }
        foreach (CharacterModel ch in ModelDb.AllCharacters)
        {
            if (ReferenceEquals(ch.CardPool, pool)
                || ReferenceEquals(ch.RelicPool, pool)
                || ReferenceEquals(ch.PotionPool, pool))
            {
                return ch.Id.Entry;
            }
        }
        return null;
    }

    private static JObj ByVocab(VocabSet vocab, string cat, Func<string, object?> make)
    {
        var o = new JObj();
        VocabSet.Category c = vocab[cat];
        for (int i = 2; i < c.Count; i++)
        {
            if (c.Retired.Contains(c.Entries[i]))
            {
                continue;
            }
            object? e = make(c.Entries[i]);
            if (e != null)
            {
                o[i.ToString()] = e;
            }
        }
        return o;
    }

    private static JObj ByModel(VocabSet vocab, string cat, string gameCat, Func<AbstractModel, object?> make)
    {
        var byEntry = new Dictionary<string, AbstractModel>(StringComparer.Ordinal);
        foreach (AbstractModel m in ModelDb.All)
        {
            if (m.Id.Category == gameCat && !VocabExport.IsMock(m))
            {
                byEntry[m.Id.Entry] = m;
            }
        }
        return ByVocab(vocab, cat, entry => byEntry.TryGetValue(entry, out AbstractModel? m) ? make(m) : null);
    }

    private static JObj BuildRelic(RelicModel r, Templates templates)
    {
        string? pool = null;
        foreach (var p in ModelDb.AllRelicPools)
        {
            if (p.AllRelicIds.Contains(r.Id))
            {
                pool = p.Id.Entry;
                break;
            }
        }
        string[] printed = templates.PrintedVars(r);
        var o = new JObj
        {
            ["rarity"] = r.Rarity.ToString(),
            ["pool"] = pool,
            ["character"] = pool == null ? null : PoolCharacter(ModelDb.AllRelicPools.First(p => p.Id.Entry == pool)),
            ["is_stackable"] = r.IsStackable,
            ["adds_pet"] = r.AddsPet,
            ["spawns_pets"] = r.SpawnsPets,
            ["has_upon_pickup_effect"] = r.HasUponPickupEffect,
            ["is_allowed_in_shops"] = r.IsAllowedInShops,
            ["printed_vars"] = Names(printed),
            ["vars"] = VarsRecord(r.DynamicVars, printed),
            ["text"] = Templates.Raw("relics", r.Id.Entry + ".description"),
        };
        try
        {
            o["merchant_cost"] = (long)r.MerchantCost;
        }
        catch
        {
            o["merchant_cost"] = null;
        }
        return o;
    }

    private static JObj BuildPotion(PotionModel p, Templates templates)
    {
        string? pool = null;
        foreach (var pp in ModelDb.AllPotionPools)
        {
            if (pp.AllPotionIds.Contains(p.Id))
            {
                pool = pp.Id.Entry;
                break;
            }
        }
        string[] printed = templates.PrintedVars(p);
        return new JObj
        {
            ["rarity"] = p.Rarity.ToString(),
            ["usage"] = p.Usage.ToString(),
            ["target_type"] = p.TargetType.ToString(),
            ["pool"] = pool,
            ["can_be_generated_in_combat"] = p.CanBeGeneratedInCombat,
            ["printed_vars"] = Names(printed),
            ["vars"] = VarsRecord(p.DynamicVars, printed),
            ["text"] = Templates.Raw("potions", p.Id.Entry + ".description"),
        };
    }

    private static JObj BuildPower(PowerModel w, Templates templates)
    {
        string[] printed = templates.PrintedVars(w);
        return new JObj
        {
            ["type"] = w.Type.ToString(),
            ["stack_type"] = w.StackType.ToString(),
            ["instance_type"] = w.InstanceType.ToString(),
            ["allow_negative"] = w.AllowNegative,
            ["should_scale_in_multiplayer"] = w.ShouldScaleInMultiplayer,
            ["printed_vars"] = Names(printed),
            ["vars"] = VarsRecord(w.DynamicVars, printed),
            ["text"] = Templates.Exists("powers", w.Id.Entry + ".smartDescription")
                ? Templates.Raw("powers", w.Id.Entry + ".smartDescription")
                : Templates.Raw("powers", w.Id.Entry + ".description"),
        };
    }

    private static JObj BuildMonster(MonsterModel m, Dictionary<string, (int min, int max)> hpByMonster)
    {
        var o = new JObj();
        (int min, int max) hp = hpByMonster.TryGetValue(m.Id.Entry, out var found) ? found : (0, 0);
        o["hp_min"] = (long)hp.min;
        o["hp_max"] = (long)hp.max;
        o["hp_min_a8"] = (long)hp.min;
        o["hp_max_a8"] = (long)hp.max;
        o["hp_sentinel"] = hp.max >= 9999;
        o["acts"] = Names(ModelDb.Acts.Where(a => a.AllMonsters.Contains(m)).Select(a => a.Id.Entry).OrderBy(x => x, StringComparer.Ordinal));
        o["encounters"] = Names(ModelDb.AllEncounters.Where(e => e.AllPossibleMonsters.Contains(m)).Select(e => e.Id.Entry).OrderBy(x => x, StringComparer.Ordinal));
        return o;
    }

    private static JObj BuildEncounter(EncounterModel e) => new()
    {
        ["room_type"] = e.RoomType.ToString(),
        ["is_weak"] = e.IsWeak,
        ["acts"] = Names(ModelDb.Acts.Where(a => a.AllEncounters.Contains(e)).Select(a => a.Id.Entry).OrderBy(x => x, StringComparer.Ordinal)),
        ["monsters"] = Names(e.AllPossibleMonsters.Select(x => x.Id.Entry).Distinct().OrderBy(x => x, StringComparer.Ordinal)),
        ["slots"] = Names(e.Slots.Where(s => !string.IsNullOrEmpty(s))),
    };

    private static JObj BuildEvent(EventModel ev)
    {
        string prefix = ev.Id.Entry + ".pages.";
        string table = ev.LocTable;
        List<string> keys = LocKeys(table).Where(k => k.StartsWith(prefix, StringComparison.Ordinal)).ToList();
        return new JObj
        {
            ["is_shared"] = ev.IsShared,
            ["is_ancient"] = ev is AncientEventModel,
            ["layout_type"] = ev.LayoutType.ToString(),
            ["loc_table"] = table,
            ["acts"] = Names(ModelDb.Acts.Where(a => a.AllEvents.Contains(ev) || a.AllAncients.Contains(ev)).Select(a => a.Id.Entry).OrderBy(x => x, StringComparer.Ordinal)),
            ["option_keys"] = Names(keys.Where(k => k.Contains(".options.", StringComparison.Ordinal) && k.EndsWith(".title", StringComparison.Ordinal)).Select(k => k.Substring(0, k.Length - 6))),
            ["page_keys"] = Names(keys.Where(k => !k.Contains(".options.", StringComparison.Ordinal) && k.EndsWith(".description", StringComparison.Ordinal))),
        };
    }

    private static IEnumerable<string> LocKeys(string table) =>
        LocManager.Instance._tables.TryGetValue(table, out var t)
            ? t.Keys.OrderBy(x => x, StringComparer.Ordinal)
            : Enumerable.Empty<string>();

    private static JObj BuildEnchantment(EnchantmentModel e, Templates templates)
    {
        string[] printed = templates.PrintedVars(e);
        return new JObj
        {
            ["show_amount"] = e.ShowAmount,
            ["is_stackable"] = e.IsStackable,
            ["has_extra_card_text"] = e.HasExtraCardText,
            ["printed_vars"] = Names(printed),
            ["vars"] = VarsRecord(e.DynamicVars, printed),
            ["text"] = Templates.Raw("enchantments", e.Id.Entry + ".description"),
        };
    }

    private static JObj BuildAffliction(AfflictionModel a, Templates templates) => new()
    {
        ["can_afflict_unplayable"] = a.CanAfflictUnplayableCards,
        ["is_stackable"] = a.IsStackable,
        ["has_extra_card_text"] = a.HasExtraCardText,
        ["printed_vars"] = Names(templates.PrintedVars(a)),
        ["text"] = Templates.Raw("afflictions", a.Id.Entry + ".description"),
    };

    private static JObj BuildAct(ActModel a) => new()
    {
        ["index"] = (long)a.Index,
        ["boss_encounters"] = Names(a.AllBossEncounters.Select(e => e.Id.Entry).OrderBy(x => x, StringComparer.Ordinal)),
        ["elite_encounters"] = Names(a.AllEliteEncounters.Select(e => e.Id.Entry).OrderBy(x => x, StringComparer.Ordinal)),
        ["ancients"] = Names(a.AllAncients.Select(e => e.Id.Entry).OrderBy(x => x, StringComparer.Ordinal)),
    };

    private static JObj BuildCharacter(CharacterModel c) => new()
    {
        ["starting_hp"] = (long)c.StartingHp,
        ["starting_gold"] = (long)c.StartingGold,
        ["max_energy"] = (long)c.MaxEnergy,
        ["base_orb_slots"] = (long)c.BaseOrbSlotCount,
        ["starting_deck"] = Names(c.StartingDeck.Select(x => x.Id.Entry)),
        ["starting_relics"] = Names(c.StartingRelics.Select(x => x.Id.Entry)),
        ["pools"] = new JObj
        {
            ["card"] = c.CardPool.Id.Entry,
            ["relic"] = c.RelicPool.Id.Entry,
            ["potion"] = c.PotionPool.Id.Entry,
        },
    };
}
