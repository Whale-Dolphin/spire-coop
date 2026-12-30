#if SPIRE_MP_M1
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Replay;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Entities.Creatures;
using SpireHost.Driver;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Managers;
using MegaCrit.Sts2.Core.Saves.Runs;
using Sts2AiMp.Core.Protocol;

namespace SpireMentor;

// No run file exists before settlement. Only a fresh lobby with one human is eligible.
// Do not call RunManager.ToSave mid-combat or upload the native save or .mcr.
internal static class CommunityRecorder
{
    private sealed class Session(RunState run, int human, string mode)
    {
        public readonly RunState Run = run;
        public readonly int Human = human;
        public readonly string Mode = mode;
        public readonly List<object> Floors = new(), Actions = new();
        public readonly List<Entry> Decisions = new();
        public readonly Dictionary<ulong, Entry> Requests = new();
        public readonly Dictionary<long, Entry> Tickets = new();
        public readonly List<object> Tapes = new();
        public readonly Dictionary<int, Offer> Offers = new();
        public readonly Dictionary<GameAction, Pending> Executing = new();
        public int TapeBytes;
        public readonly HashSet<string> TapeHashes = new();
        public string? Actor, Critic;
        public int Bytes;
        public int Vocab, Catalog, Flags;
        public bool Detail => Mode is "replay" or "local";
    }

    private sealed class Entry
    {
        [System.Text.Json.Serialization.JsonIgnore] public ulong Request;
        public int decision_id, step_id, floor, seat, type, n_actions;
        public required string controller, mode;
        public required byte[] spob;
        public object? state;
        public string before
        {
            get
            {
                var b = (byte[])spob.Clone();
                foreach (int word in new[] { 5, 6, 13, 14 }) Array.Clear(b, 4 * word, 4);
                return Convert.ToHexStringLower(SHA256.HashData(b));
            }
        }
        public double[]? probs;
        public bool? wait;
        public int? recommended;
        public double? win_probability;
        // The model reply is not an execution receipt. Live rows may be filtered.
        public int? selected;
        public int[]? selected_row;
        public string? after => null;
    }

    private static readonly object Gate = new();
    private static Session? current;
    private static RunState? fresh;
    private static int mainThread;
    private static string? Symbol(string? s) => s != null && Regex.IsMatch(s, @"\A[A-Za-z_][A-Za-z_0-9.]{0,95}\z")
        ? s.ToUpperInvariant() : null;
    private static string? Hash(string? s) => s != null && Regex.IsMatch(s, @"\A[a-f0-9]{64}\z") ? s : null;

    internal static void Install(Harmony h)
    {
        mainThread = Environment.CurrentManagedThreadId;
        HarmonyMethod Hook(string name) => new(typeof(CommunityRecorder), name);
        h.Patch(AccessTools.Method(typeof(RunManager), "CleanUp"), prefix: Hook(nameof(Discard)));
        h.Patch(AccessTools.Method(typeof(RunManager), "Abandon"), prefix: Hook(nameof(Discard)));
        h.Patch(AccessTools.Method(typeof(RunManager), "SetUpSavedMultiplayer"), prefix: Hook(nameof(Discard)));
        h.Patch(AccessTools.Method(typeof(RunManager), "SetUpNewMultiplayer"), postfix: Hook(nameof(New)));
        h.Patch(AccessTools.Method(typeof(RunSaveManager), "SaveRun", new[]{typeof(SerializableRun),typeof(bool)}),
            postfix: Hook(nameof(Floor)));
        h.Patch(AccessTools.Method(typeof(CombatReplay), nameof(CombatReplay.Anonymized)), postfix: Hook(nameof(Tape)));
        h.Patch(AccessTools.Method(typeof(CombatReplayWriter), "StopRecording"), prefix: Hook(nameof(CaptureLastTape)));
        h.Patch(AccessTools.Method(typeof(RunHistorySaveManager), "SaveHistory"), postfix: Hook(nameof(Settle)));
        CommunityConsent.Init();
    }

    internal static void Discard()
    {
        lock (Gate)
        {
            if (current != null) Logger.Log("[Community] recording discarded before settlement");
            fresh = null;
            current = null;
        }
        Unsubscribe();
    }

    private static ActionExecutor? executor;
    private static void Unsubscribe()
    {
        lastCaptured=null;
        if (executor == null) return;
        executor.BeforeActionExecuted -= ActionStarting;
        executor.AfterActionExecuted -= ActionDone;
        executor = null;
    }

    // Never include a native recording in either upload scope. Observe the game's
    // already anonymized copy, without changing its writer or reading a previous file.
    private static CombatReplay? lastCaptured;
    private static void CaptureLastTape(CombatReplayWriter? __instance)
    {
        if (current?.Mode!="local" || __instance==null) return;
        try
        {
            var t=AccessTools.Field(typeof(CombatReplayWriter),"_replay")?.GetValue(__instance) as CombatReplay;
            if (t?.serializableRun!=null && t.events.Count>0 && !ReferenceEquals(t,lastCaptured))
                _=t.Anonymized(); // Tape receives the anonymized return value.
        }
        catch { Logger.Log("[Community] no final tape"); }
    }

    private static void Tape(CombatReplay __instance, CombatReplay __result)
    {
        try
        {
            var s = current;
            if (s?.Mode != "local" || __result?.serializableRun == null || __result.events.Count == 0 ||
                s.TapeBytes >= (32<<20) || !ReferenceEquals(s.Run, RunManager.Instance.DebugOnlyGetState())) return;
            var writer = new PacketWriter { WarnOnGrow = false };
            writer.Write(__result);
            if (s.TapeBytes + writer.BytePosition > (32<<20)) return;
            var data = writer.Buffer.AsSpan(0,writer.BytePosition).ToArray();
            string sha256=Convert.ToHexStringLower(SHA256.HashData(data));
            lastCaptured=__instance;
            if (!s.TapeHashes.Add(sha256)) return;
            s.TapeBytes += data.Length;
            s.Tapes.Add(new { floor=s.Run.TotalFloor, mcr=data, sha256 });
        }
        catch { Logger.Log("[Community] native replay unavailable"); }
    }
    private static void New(RunState __0)
    {
        Discard();
        if (CommunityConsent.Mode is "stats" or "local" or "replay")
        {
            Logger.Log("[Community] new multiplayer run");
            fresh = __0;
            Begin(__0);
        }
    }

    internal static void Begin(RunState run)
    {
        try
        {
            lock (Gate)
            {
                if (!ReferenceEquals(run, fresh) || current != null || RunManager.Instance.NetService.Type != NetGameType.Host)
                    return;
                var human = Enumerable.Range(0, run.Players.Count)
                    .Where(i => !SimAiPartner.All.Any(p => p.NetId == run.Players[i].NetId)).ToArray();
                if (human.Length != 1 || run.Players.Count is < 2 or > 4 ||
                    run.Players[human[0]].NetId != RunManager.Instance.NetService.NetId) return;
                mainThread = Environment.CurrentManagedThreadId;
                current = new Session(run, human[0], CommunityConsent.Mode);
                Logger.Log($"[Community] {MainFile.ModVersion} scope={current.Mode} recording started");
                if (current.Detail && RunManager.Instance.ActionExecutor is {} e)
                {
                    executor = e;
                    e.BeforeActionExecuted += ActionStarting;
                    e.AfterActionExecuted += ActionDone;
                }
                fresh = null;
            }
        }
        catch (Exception e) { Logger.Log("[Community] begin failed: " + e.GetType().Name); Discard(); }
    }

    private static object Rng(SerializableRng r) => new { r.counter, state = new[] {
        r.state0.ToString("x16"), r.state1.ToString("x16"), r.state2.ToString("x16"), r.state3.ToString("x16") } };

    private static object? Counters(SavedProperties? p) => p?.ints?
        .Select(x => new { name = Symbol(x.name), value = x.value }).ToArray();

    private static void Floor(SerializableRun __0, bool __1)
    {
        try
        {
            if (!__1) return;
            if (fresh != null) Begin(fresh);
            var s = current;
            var save = __0;
            if (s == null || !s.Detail || !ReferenceEquals(s.Run, RunManager.Instance.DebugOnlyGetState())) return;
            if (s.Floors.Count >= 512 || !save.Players.Select(p => p.NetId).SequenceEqual(s.Run.Players.Select(p => p.NetId)))
            { Logger.Log("[Community] checkpoint limit or changed seats"); Discard(); return; }
            var map = save.Acts[save.CurrentActIndex].SavedMap;
            var rooms = save.Acts[save.CurrentActIndex].SerializableRooms;
            s.Floors.Add(new {
                floor = s.Run.TotalFloor, act = save.CurrentActIndex + 1,
                type = save.PreFinishedRoom == null ? "ENTRY" : "POST_COMBAT",
                room_type = Symbol(s.Run.CurrentMapPoint?.PointType.ToString()),
                route = save.VisitedMapCoords.Select(c => new[]{c.col,c.row}).ToArray(),
                map = map?.Points?.Select(p => new { col=p.Coord.col,row=p.Coord.row,type=Symbol(p.PointType.ToString()),
                    children=p.ChildCoords?.Select(c => new[]{c.col,c.row}).ToArray() }).ToArray(),
                events = save.EventsSeen.Select(x => Symbol(x.Entry)).ToArray(),
                pool = new { normal=rooms.NormalEncounterIds.Select(x => Symbol(x.Entry)).ToArray(),
                    elite=rooms.EliteEncounterIds.Select(x => Symbol(x.Entry)).ToArray(),
                    events=rooms.EventIds.Select(x => Symbol(x.Entry)).ToArray(),
                    seen=new[]{rooms.NormalEncountersVisited,rooms.EliteEncountersVisited,rooms.EventsVisited},
                    boss=Symbol(rooms.BossId?.Entry),boss2=Symbol(rooms.SecondBossId?.Entry) },
                rng = save.SerializableRng.Rngs.Select(k => new { name=Symbol(k.Key.ToString()),state=Rng(k.Value) }).ToArray(),
                players = save.Players.Select((p,i) => new { seat=i, hp=p.CurrentHp,max_hp=p.MaxHp,
                    gold=p.Gold,slots=p.MaxPotionSlotCount,max_energy=p.MaxEnergy,
                    rng=p.Rng.Rngs.Select(k => new { name=Symbol(k.Key.ToString()),state=Rng(k.Value) }).ToArray(),
                    deck=p.Deck.Select(c => new { id=Symbol(c.Id?.Entry),level=c.CurrentUpgradeLevel,
                        enchant=Symbol(c.Enchantment?.Id?.Entry),amount=c.Enchantment?.Amount,counters=Counters(c.Props) }).ToArray(),
                    relics=p.Relics.Select(r => new { id=Symbol(r.Id?.Entry),counters=Counters(r.Props) }).ToArray(),
                    potions=p.Potions.Select(x => new { id=Symbol(x.Id?.Entry),col=x.SlotIndex }).ToArray() }).ToArray()
            });
        }
        catch { Logger.Log("[Community] skipped an unavailable save checkpoint"); }
    }

    private static object Cards(IEnumerable<CardModel> pile) => pile.Select(c => new {
        id=Symbol(c.Id.Entry),level=c.CurrentUpgradeLevel,enchant=Symbol(c.Enchantment?.Id.Entry),
        row=NetCombatCardDb.Instance.TryGetCardId(c,out uint id)?(uint?)id:null }).ToArray();

    private static object? View(RunState run)
    {
        if (Environment.CurrentManagedThreadId != mainThread || CombatManager.Instance.DebugOnlyGetState() is not {} combat)
            return null;
        return new { round=combat.RoundNumber,side=Symbol(combat.CurrentSide.ToString()),
            players=run.Players.Select((p,i) => {
                var c=p.PlayerCombatState;
                return new {seat=i,hp=p.Creature.CurrentHp,max_hp=p.Creature.MaxHp,block=p.Creature.Block,
                    energy=c?.Energy,stars=c?.Stars,phase=Symbol(c?.Phase.ToString()),turn=c?.TurnNumber,
                    powers=p.Creature.Powers.Select(x => new {id=Symbol(x.Id.Entry),amount=x.Amount}).ToArray(),
                    hand=c==null?null:Cards(c.Hand.Cards),draw=c==null?null:Cards(c.DrawPile.Cards),
                    discard=c==null?null:Cards(c.DiscardPile.Cards),exhaust=c==null?null:Cards(c.ExhaustPile.Cards),
                    play=c==null?null:Cards(c.PlayPile.Cards)};
            }).ToArray(),
            enemies=combat.Enemies.Select(e=>new { id=Symbol(e.ModelId?.Entry),hp=e.CurrentHp,max_hp=e.MaxHp,
                block=e.Block,target=e.CombatId,move=Symbol(e.Monster?.NextMove?.Id),
                powers=e.Powers.Select(x => new {id=Symbol(x.Id.Entry),amount=x.Amount}).ToArray() }).ToArray()
        };
    }

    internal static void Frame(DecisionRequestMeta meta, ReadOnlyMemory<byte> payload)
    {
        try
        {
            var s = current;
            if (s == null || !s.Detail || payload.Length < 640 || Environment.CurrentManagedThreadId != mainThread) return;
            int Word(int i) => BitConverter.ToInt32(payload.Span.Slice(i*4,4));
            var actor = Hash(SimMpM1Runtime.Client?.LastHandshake?.ActorHash);
            int flags = SimMpM1Runtime.Encoder?.ResetFlags ?? 0;
            if (s.Bytes + payload.Length > 96*1024*1024 || s.Decisions.Count >= 12000 || (flags&1024)!=0 ||
                (s.Decisions.Count > 0 && (s.Vocab != Word(3) || s.Catalog != Word(4) || s.Actor != actor || s.Flags != flags)))
            {
                Logger.Log("[Community] discarded: frame limit, unsupported flags or changed model/schema");
                Discard();
                return;
            }
            s.Actor=actor; s.Vocab=Word(3); s.Catalog=Word(4); s.Flags=flags;
            object? view=null;
            try { if (CombatManager.Instance.IsInProgress) view=View(s.Run); } catch { }
            var d = new Entry { Request=meta.RequestId, decision_id=s.Decisions.Count, step_id=Word(6), floor=Word(27),
                seat=meta.Seat, mode=meta.Mode, type=Word(16), n_actions=Word(12), state=view,
                spob=payload.ToArray(), controller=meta.Seat!=s.Human ? "ai" :
                    SimRuntime.AdvisorAutoplayArmed ? "autoplay" : "human" };
            lock (Gate)
            {
                if (current != s) return;
                s.Bytes+=payload.Length;
                s.Decisions.Add(d);
                if (s.Decisions.Count == 1) Logger.Log("[Community] first decision recorded");
                s.Requests[meta.RequestId]=d;
                if (meta.TeamWinTicket>0) s.Tickets[meta.TeamWinTicket]=d;
            }
        }
        catch (Exception e) { Logger.Log("[Community] frame failed: " + e.GetType().Name); Discard(); }
    }

    internal static void Reply(DecisionReplyMessage r)
    {
        lock (Gate)
        {
            if (current == null || !current.Requests.Remove(r.RequestId, out var d) || d.seat != r.Seat) return;
            d.wait=r.IsWait;
            if (!r.IsWait && r.ActionIndex>=0 && r.ActionIndex<d.n_actions) d.recommended=r.ActionIndex;
            if (r.Probs != null && (r.Probs.Count == d.n_actions || r.Probs.Count == d.n_actions+1)
                && r.Probs.All(p => p is >= 0 and <= 1)) d.probs=r.Probs.ToArray();
        }
    }

    internal static void Estimate(StateEventMessage e)
    {
        lock (Gate)
        {
            if (current == null || !current.Tickets.Remove(e.TeamWinTicket, out var d)) return;
            if (e.TeamWinProbability is >= 0 and <= 1)
            {
                current.Critic=Hash(e.CriticHash);
                d.win_probability=e.TeamWinProbability;
            }
        }
    }

    private readonly record struct Move(Verb Verb, uint Source, uint? Target);
    private sealed record Offer(Entry Frame, int Floor, Dictionary<Move,int> Rows);
    private sealed record Pending(Entry? Frame, int Index, object? State);
    private static int Seat(Session s, GameAction a) =>
        Enumerable.Range(0,s.Run.Players.Count).FirstOrDefault(i=>s.Run.Players[i].NetId==a.OwnerId,-1);

    // Called synchronously while the builder still owns the Decision. Store only
    // value identities. Card model ids alone cannot distinguish two copies.
    internal static void Bind(DecisionRequestMeta meta, Decision decision, int[] indices)
    {
        try
        {
            var s=current;
            if (s==null || !s.Detail) return;
            s.Offers.Remove(meta.Seat);
            if (decision.Kind!=DecisionKind.Combat || s.Decisions.Count==0) return;
            var d=s.Decisions[^1];
            if (d.state==null || d.seat!=meta.Seat || d.n_actions!=indices.Length || d.Request!=meta.RequestId) return;
            var rows=new Dictionary<Move,int>();
            for (int i=0; i<indices.Length; i++)
            {
                var a=decision.Actions[indices[i]];
                if (a.Seat!=meta.Seat) continue;
                uint? target=(a.Target.Object as Creature)?.CombatId;
                Move? key=a.Verb switch {
                    Verb.PlayCard when a.Source.Object is CardModel c && NetCombatCardDb.Instance.TryGetCardId(c,out uint id)
                        => new Move(a.Verb,id,target),
                    Verb.UsePotion => new Move(a.Verb,(uint)a.Source.Index,target),
                    Verb.EndTurn => new Move(a.Verb,0,null),
                    _ => null
                };
                if (key.HasValue && !rows.TryAdd(key.Value,i)) rows[key.Value]=-1;
            }
            s.Offers[meta.Seat]=new Offer(d,s.Run.TotalFloor,rows);
        }
        catch { }
    }

    private static void ActionStarting(GameAction a)
    {
        try
        {
            var s=current;
            if (s==null || !s.Detail || s.Executing.Count>=128 || s.Executing.ContainsKey(a)) return;
            Move? key=a switch {
                PlayCardAction play => new Move(Verb.PlayCard,play.NetCombatCard.CombatCardIndex,play.TargetId),
                UsePotionAction pot => new Move(Verb.UsePotion,pot.PotionIndex,pot.TargetId),
                EndPlayerTurnAction => new Move(Verb.EndTurn,0,null),
                _ => null
            };
            if (!key.HasValue) return;
            object? view=View(s.Run);
            int seat=Seat(s,a);
            bool offered=s.Offers.Remove(seat,out var offer);
            s.Offers.Clear();
            if (offered && offer!.Floor==s.Run.TotalFloor && offer.Rows.TryGetValue(key.Value,out int index) && index>=0)
                s.Executing[a]=new Pending(offer.Frame,index,view);
            else s.Executing[a]=new Pending(null,-1,view);
        }
        catch { }
    }

    private static string? ViewHash(object? view) => view==null ? null :
        Convert.ToHexStringLower(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(view)));

    private static void ActionDone(GameAction __0)
    {
        var s=current;
        if (s == null || !s.Detail || __0 == null) return;
        if (__0.Exception != null) { s.Executing.Remove(__0); return; }
        try
        {
            if (s.Actions.Count>=30000) { Discard(); return; }
            var a=__0;
            int seat=Seat(s,a);
            s.Executing.Remove(a,out var pending);
            string? before=ViewHash(pending?.State), after=null;
            if (pending!=null) { try { after=ViewHash(View(s.Run)); } catch { } }
            int? decision_id=null;
            if (pending?.Frame is {} d && before!=null && before==ViewHash(d.state) && d.selected==null)
            {
                int offset=BitConverter.ToInt32(d.spob,4*(80+15*5+3))+pending.Index*28;
                int[] row=Enumerable.Range(0,7).Select(i=>BitConverter.ToInt32(d.spob,offset+i*4)).ToArray();
                if (row[1]==seat)
                {
                    decision_id=d.decision_id;
                    d.selected=pending.Index;
                    d.selected_row=row;
                }
            }
            s.Actions.Add(new {id=a.Id,seat,decision_id,before,after,action=Symbol(a.GetType().Name),floor=s.Run.TotalFloor,
                count=s.Decisions.Count, name=a is PlayCardAction card ? Symbol(card.CardModelId.Entry) : null,
                target=a is PlayCardAction play ? play.TargetId : a is UsePotionAction pot ? pot.TargetId : null,
                row=a is PlayCardAction cardAction ? (int?)cardAction.NetCombatCard.CombatCardIndex : null,
                col=a is UsePotionAction use ? (int?)use.PotionIndex : null});
        }
        catch { }
    }

    // The history confirms item outcomes, not which HUD recommendation caused them.
    // Keep all offers, including unpicked ones, distinct from explicit skip actions.
    private static void AddHistory(Session s, RunHistory h)
    {
        int floor = 0;
        foreach (var act in h.MapPointHistory.Select((points,index) => (points,index)))
        foreach (var point in act.points)
        {
            ++floor;
            var seats = point.PlayerStats.Select(p => new {
                seat = h.Players.FindIndex(x => x.Id == p.PlayerId),
                hp = p.CurrentHp, max_hp = p.MaxHp, gold = p.CurrentGold,
                rewards = p.CardChoices.Select(c => new {
                    id = Symbol(c.Card.Id?.Entry), level = c.Card.CurrentUpgradeLevel,
                    enchant = Symbol(c.Card.Enchantment?.Id?.Entry), picked = c.wasPicked
                }).ToArray(),
                relics = p.RelicChoices.Select(c => new {id=Symbol(c.choice?.Entry),picked=c.wasPicked}).ToArray(),
                potions = p.PotionChoices.Select(c => new {id=Symbol(c.choice?.Entry),picked=c.wasPicked}).ToArray(),
                rest = p.RestSiteChoices.Select(Symbol).ToArray(),
                bought = p.BoughtRelics.Concat(p.BoughtPotions).Concat(p.BoughtColorless)
                    .Select(x => Symbol(x.Entry)).ToArray(),
                used = p.PotionUsed.Select(x => Symbol(x.Entry)).ToArray()
            }).ToArray();
            s.Floors.Add(new {floor, act=act.index+1, type="HISTORY", room_type=Symbol(point.MapPointType.ToString()),
                rooms=point.Rooms.Select(x=>new {type=Symbol(x.RoomType.ToString()),id=Symbol(x.ModelId?.Entry),turn=x.TurnsTaken}).ToArray(),
                players=seats});
        }
    }

    private static void Settle(RunHistory __0)
    {
        try
        {
            if (current?.Mode=="local" && !__0.WasAbandoned && !RunManager.Instance.IsAbandoned)
                CaptureLastTape(RunManager.Instance.CombatReplayWriter);
            Session? s;
            lock (Gate) { s=current; current=null; fresh=null; }
            Unsubscribe();
            var h=__0;
            if (s == null) return;
            string? skip = (h.WasAbandoned || RunManager.Instance.IsAbandoned) ? "abandoned"
                : h.Seed!=s.Run.Rng.StringSeed ? "different run"
                : RunManager.Instance.NetService?.Type != NetGameType.Host ? "not host"
                : s.Mode!=CommunityConsent.Mode ? "permission changed"
                : !h.Players.Select(p=>p.Id).SequenceEqual(s.Run.Players.Select(p=>p.NetId)) ? "seat mismatch"
                : s.Detail && s.Decisions.Count==0 && s.Tapes.Count==0 ? "no decisions" : null;
            if (skip != null) { Logger.Log("[Community] skipped: " + skip); return; }
            Logger.Log($"[Community] {MainFile.ModVersion} scope={s.Mode} settled");
            if (s.Detail)
            {
                try { AddHistory(s,h); }
                catch { Logger.Log("[Community] optional room history incomplete"); }
            }
            var id=Guid.NewGuid();
            var run=new {
                schema_version=1,consent_version=1,run_id=id,source="client",scope=s.Detail?"replay":"stats",
                game_version=SimGameVersion.Wire,mod_version=MainFile.ModVersion,actor_hash=s.Actor,critic_hash=s.Critic,
                ascension=h.Ascension,seed=s.Detail?h.Seed:null,reset_flags=s.Flags,vocab_hash=s.Vocab,catalog_hash=s.Catalog,
                players=h.Players.Select((p,i)=>new {seat=i,character=Symbol(p.Character.Entry),control=i==s.Human?"human":"ai"}).ToArray(),
                floors=s.Floors,decisions=s.Decisions,actions=s.Actions,
                result=new {victory=h.Win,floor=s.Run.TotalFloor,act=s.Run.CurrentActIndex+1,
                    killed_by=Symbol(h.KilledByEncounter?.Entry ?? h.KilledByEvent?.Entry)}
            };
            if (s.Mode=="local")
            {
                var local=run.GetType().GetProperties().ToDictionary(p=>p.Name,p=>p.GetValue(run));
                local["scope"]="local";
                local["local_combat_replays"]=s.Tapes;
                CommunityConsent.Finish(id,local,s.Mode);
            }
            else CommunityConsent.Finish(id,run,s.Mode);
        }
        catch { Logger.Log("[Community] incomplete run discarded"); }
    }
}
#endif
