"""Team-level behaviour metrics that do not depend on which seat acted (same definition for both eval arms).

team_vuln_first_rate, counted per (combat turn, enemy):
  opportunity: at some decision of the turn the enemy is alive and NOT vulnerable, and the TEAM frame's legal
               actions (all seats) contain both a vulnerable-applying card play that hits it and an attack card
               play that hits it;
  outcome:     the first attack-card play hitting that enemy after the opportunity (vulnerable-applying cards
               excluded, so Bash-like cards count as setup) -> success iff the enemy already has vulnerable in
               the frame where that attack is chosen. Opportunities never resolved in their turn are counted as
               `no_attack`, outside the rate's denominator.
"Hits" uses the catalog `target_type` of the card: AnyEnemy -> the TGT_ROW enemy; AllEnemies -> every alive
enemy; RandomEnemy -> unknown target: never counted as hitting, never resolves an opportunity, and is reported
separately (`random_target` plays during open opportunities). Other target types (Self / None / allies) hit no
enemy (one vulnerable card is Self-targeted: MAD_SCIENCE).

Enemy identity: the observation has no per-instance id (the engine's CombatId is hidden by design,
host/DRIVER-API.md:970; PUB tables are keyed by CREATURES row). CREATURES rows are "allies, then enemies in slot
order" (DRIVER-API.md:632), dead enemies are dropped from the table, and CreatureCol.POS is the current ordinal,
so rows and POS both shift when a summon is inserted or an enemy dies. `EnemyIdTracker` therefore assigns
persistent ids by matching consecutive combat frames on (SLOT_ID, MODEL_ID, MAX_HP), order-preserving, and
inside a group of identical triples picks the subsequence with the smallest total |HP change|. Residual risk:
identical (slot, model, max HP) enemies whose HP also tie when one of them disappears, or a MAX_HP change.
In-combat prompt frames (KIND != COMBAT, e.g. a discard choice) are skipped, not treated as combat end.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spire.schema import ActionCol, CardCol, CreatureCol, CreatureKind, G, Kind, PowerCol, Table, Verb

EnemyKey = int  # persistent id from EnemyIdTracker
SKIP = "skip"  # extract_vuln_view result for in-combat prompt frames

# Executed-action kinds (VulnView.exec_kind)
EXEC_ATTACK = "attack"  # attack card with a known target set
EXEC_RANDOM = "random_target"  # RandomEnemy attack card
EXEC_VULN = "vuln_card"  # vulnerable-applying card (may also deal damage)
EXEC_OTHER_CARD = "other_card"
EXEC_POTION = "potion"
EXEC_END_TURN = "end_turn"
EXEC_OTHER = "other"


def load_card_target_types(catalog_json: Path) -> dict[int, str]:
    """card vocab id -> catalog `target_type` (identical across upgrade levels in v0.115)."""
    cards = json.loads(Path(catalog_json).read_text())["categories"]["card"]
    return {int(k): str(levels[0]["target_type"]) for k, levels in cards.items()}


@dataclass(frozen=True)
class VulnView:
    """What the tracker needs from one pre-decision TEAM frame plus the action executed on it."""

    turn_key: tuple[int, ...]
    alive_enemies: frozenset[EnemyKey]
    vulnerable: frozenset[EnemyKey]
    vuln_targets: frozenset[EnemyKey]  # enemies some legal vulnerable-applying play hits
    attack_targets: frozenset[EnemyKey]  # enemies some legal attack (non-vulnerable-applying) play hits
    exec_kind: str = EXEC_OTHER
    exec_hits: frozenset[EnemyKey] = frozenset()  # enemies the executed card hits (known targets only)
    exec_card: int = -1
    exec_seat: int = -1  # seat of the executed action (ActionCol.SEAT)


class EnemyIdTracker:
    """CREATURES row -> persistent enemy id across the frames of one combat."""

    def __init__(self) -> None:
        self._combat: tuple[int, ...] | None = None
        self._prev: list[
            tuple[int, tuple[int, int, int], int]
        ] = []  # (id, (slot, model, max_hp), hp) in row order
        self._next_id = 0

    def assign(self, frame: Any) -> dict[int, EnemyKey]:
        g = frame.gvals
        combat = (int(g[int(G.ACT_INDEX)]), int(g[int(G.TOTAL_FLOOR)]), int(g[int(G.COMBATS_WON)]))
        if combat != self._combat:
            self._combat, self._prev = combat, []
        ct = frame.table(Table.CREATURES)
        cur = [
            (
                r,
                (
                    int(ct[r, int(CreatureCol.SLOT_ID)]),
                    int(ct[r, int(CreatureCol.MODEL_ID)]),
                    int(ct[r, int(CreatureCol.MAX_HP)]),
                ),
                int(ct[r, int(CreatureCol.HP)]),
            )
            for r in range(len(ct))
            if int(ct[r, int(CreatureCol.KIND)]) == int(CreatureKind.ENEMY)
        ]
        out: dict[int, EnemyKey] = {}
        for trip in dict.fromkeys(t for _, t, _ in cur):
            c = [(r, hp) for r, t, hp in cur if t == trip]
            p = [(i, hp) for i, t, hp in self._prev if t == trip]
            k = min(len(c), len(p))
            # order-preserving pairing of k prev with k cur members minimising total |HP change|
            best = min(
                (
                    (pc, cc)
                    for pc in itertools.combinations(range(len(p)), k)
                    for cc in itertools.combinations(range(len(c)), k)
                ),
                key=lambda pair: sum(abs(p[a][1] - c[b][1]) for a, b in zip(*pair)),
                default=((), ()),
            )
            matched = dict(zip(best[1], best[0]))
            for j, (r, _) in enumerate(c):
                if j in matched:
                    out[r] = p[matched[j]][0]
                else:
                    out[r] = self._next_id
                    self._next_id += 1
        self._prev = [(out[r], t, hp) for r, t, hp in cur]
        return out


def extract_vuln_view(
    frame: Any, host_action: int, coop_cat: Any, target_types: dict[int, str], ids: EnemyIdTracker
) -> VulnView | str | None:
    """None outside combat, SKIP on in-combat prompt frames. `host_action`: executed row of the raw TEAM frame."""
    g = frame.gvals
    if int(g[int(G.IN_COMBAT)]) == 0:
        return None
    if int(g[int(G.KIND)]) != int(Kind.COMBAT):
        return SKIP
    ct = frame.table(Table.CREATURES)
    keys = ids.assign(frame)
    alive_rows = {r for r in keys if int(ct[r, int(CreatureCol.ALIVE)]) != 0}
    alive = frozenset(keys[r] for r in alive_rows)
    vuln = frozenset(
        keys[int(p[int(PowerCol.OWNER_ROW)])]
        for p in frame.table(Table.POWERS)
        if int(p[int(PowerCol.POWER_ID)]) == coop_cat.vuln_power_id
        and int(p[int(PowerCol.AMOUNT)]) > 0
        and int(p[int(PowerCol.OWNER_ROW)]) in alive_rows
    )
    cards = frame.table(Table.CARDS)
    acts = frame.actions

    def _classify(row: int) -> tuple[str, frozenset[EnemyKey], int]:
        a = acts[row]
        verb = int(a[int(ActionCol.VERB)])
        if verb == int(Verb.END_TURN):
            return EXEC_END_TURN, frozenset(), -1
        if verb == int(Verb.USE_POTION):
            return EXEC_POTION, frozenset(), -1
        if verb != int(Verb.PLAY_CARD) or int(a[int(ActionCol.SRC_TABLE)]) != int(Table.CARDS):
            return EXEC_OTHER, frozenset(), -1
        sr = int(a[int(ActionCol.SRC_ROW)])
        cid = int(cards[sr, int(CardCol.CARD_ID)])
        tt = target_types.get(cid, "None")
        tgt = int(a[int(ActionCol.TGT_ROW)])
        if tt == "AnyEnemy":
            hits = frozenset({keys[tgt]}) if tgt in alive_rows else frozenset()
        elif tt == "AllEnemies":
            hits = alive
        else:
            hits = frozenset()
        if cid in coop_cat.vuln_apply_cards:
            return EXEC_VULN, hits, cid
        if cid in coop_cat.attack_cards:
            return (EXEC_RANDOM, frozenset(), cid) if tt == "RandomEnemy" else (EXEC_ATTACK, hits, cid)
        return EXEC_OTHER_CARD, hits, cid

    vt: set[EnemyKey] = set()
    at: set[EnemyKey] = set()
    for row in range(len(acts)):
        kind, hits, _ = _classify(row)
        if kind == EXEC_VULN:
            vt |= hits
        elif kind == EXEC_ATTACK:
            at |= hits
    ek, eh, ec = (
        _classify(int(host_action)) if 0 <= int(host_action) < len(acts) else (EXEC_OTHER, frozenset(), -1)
    )
    es = int(acts[int(host_action), int(ActionCol.SEAT)]) if 0 <= int(host_action) < len(acts) else -1
    key = (
        int(g[int(G.ACT_INDEX)]),
        int(g[int(G.TOTAL_FLOOR)]),
        int(g[int(G.COMBATS_WON)]),
        int(g[int(G.COMBAT_ROUND)]),
    )
    return VulnView(key, alive, vuln, frozenset(vt), frozenset(at), ek, eh, ec, es)


# Every reason `classify_no_attack` can return (summaries list them all, zeros included, so arms line up).
NO_ATTACK_REASONS = (
    "attacked_other_enemy",
    "hit_only_by_vuln_card",
    "team_no_attack",
    "random_target_only",
    "died_after_end_turn",
    "died_when_other_enemy_attacked",
    "died_by_attack",
    "died_by_vuln_card",
    "died_by_random_target",
    "died_by_other_card",
    "died_by_potion",
    "died_by_other",
)


def classify_no_attack(steps: list[VulnView], start: int, enemy: EnemyKey, next_view: VulnView | None) -> str:
    """Why an opportunity opened at steps[start] was never resolved within its turn."""
    seq = steps[start:]
    for i, v in enumerate(seq):
        nxt = seq[i + 1] if i + 1 < len(seq) else next_view
        dead_next = nxt is None or nxt.turn_key != v.turn_key or enemy not in nxt.alive_enemies
        if enemy in v.alive_enemies and dead_next and (nxt is None or enemy not in nxt.alive_enemies):
            if v.exec_kind == EXEC_END_TURN:
                return "died_after_end_turn"  # end-of-turn damage / enemy-turn effects
            if v.exec_kind == EXEC_ATTACK and enemy not in v.exec_hits:
                return "died_when_other_enemy_attacked"  # linked enemies (segments, minions of a leader)
            return f"died_by_{v.exec_kind}"
    kinds = [v.exec_kind for v in seq]
    if any(v.exec_kind == EXEC_VULN and enemy in v.exec_hits for v in seq):
        return "hit_only_by_vuln_card"
    if any(v.exec_kind == EXEC_ATTACK for v in seq):
        return "attacked_other_enemy"
    if EXEC_RANDOM in kinds:
        return "random_target_only"
    return "team_no_attack"


@dataclass
class TeamVulnTracker:
    keep_audit: bool = False
    opportunities: int = 0
    successes: int = 0
    no_attack: int = 0
    random_target_plays: int = 0
    cross_seat_first: int = 0  # successes whose vulnerable came from a different seat than the attacker
    _vuln_by: dict[EnemyKey, int] = field(default_factory=dict)  # enemy -> seat that last applied vulnerable
    no_attack_reasons: Counter = field(default_factory=Counter)
    audit: list[dict] = field(default_factory=list)
    _turn: tuple[int, ...] | None = None
    _steps: list[VulnView] = field(default_factory=list)
    _open: dict[EnemyKey, int] = field(default_factory=dict)  # enemy -> step index of its opportunity
    _seen: set[EnemyKey] = field(default_factory=set)

    def _close_turn(self, next_view: VulnView | None) -> None:
        for e, start in self._open.items():
            reason = classify_no_attack(self._steps, start, e, next_view)
            self.no_attack += 1
            self.no_attack_reasons[reason] += 1
            if self.keep_audit:
                self.audit.append(
                    {
                        "turn": list(self._turn or ()),
                        "enemy": e,
                        "reason": reason,
                        "steps": [
                            {
                                "kind": v.exec_kind,
                                "card": v.exec_card,
                                "hits": sorted(v.exec_hits),
                                "alive": sorted(v.alive_enemies),
                                "vuln": sorted(v.vulnerable),
                            }
                            for v in self._steps[start:]
                        ],
                        "next_alive": None if next_view is None else sorted(next_view.alive_enemies),
                        "next_same_turn": next_view is not None and next_view.turn_key == self._turn,
                    }
                )
        self._open = {}
        self._steps = []
        self._seen = set()

    def update(self, view: VulnView | str | None) -> None:
        if view == SKIP:
            return
        if view is None or view.turn_key != self._turn:
            self._close_turn(view)
            self._turn = None if view is None else view.turn_key
            if view is None:
                return
        idx = len(self._steps)
        self._steps.append(view)
        for e in view.alive_enemies - view.vulnerable - self._seen:
            if e in view.vuln_targets and e in view.attack_targets:
                self._seen.add(e)
                self._open[e] = idx
                self.opportunities += 1
        if view.exec_kind == EXEC_RANDOM and self._open:
            self.random_target_plays += 1
        if view.exec_kind == EXEC_VULN:
            for e in view.exec_hits:
                self._vuln_by[e] = view.exec_seat
        if view.exec_kind == EXEC_ATTACK:
            for e in view.exec_hits & set(self._open):
                ok = e in view.vulnerable
                self.successes += int(ok)
                self.cross_seat_first += int(ok and self._vuln_by.get(e, view.exec_seat) != view.exec_seat)
                del self._open[e]

    def finish(self) -> dict[str, Any]:
        """Counts; rate = team_vuln_first / (team_vuln_opps - team_vuln_no_attack)."""
        self._close_turn(None)
        return {
            "team_vuln_opps": self.opportunities,
            "team_vuln_first": self.successes,
            "team_vuln_no_attack": self.no_attack,
            "team_vuln_random_target_plays": self.random_target_plays,
            "team_vuln_first_cross_seat": self.cross_seat_first,
            "team_vuln_no_attack_reasons": dict(self.no_attack_reasons),
        }


@dataclass
class FightTracker:
    """Per-fight team outcomes from pre-decision TEAM frames (same definition for both arms):
    hp_loss_frac: (team HP at the fight's first frame - at its last frame) / team max HP, averaged over fights
                  (the post-fight frame is not seen, so the last enemy turn's damage is included only if a
                  decision followed it inside the fight);
    unblocked_dmg: per player turn, at its last decision frame, sum over seats of max(0, displayed incoming
                  damage - block) (approximation of "blockable damage left unblocked");
    potion uses by room type (G.ROOM_TYPE vocab name)."""

    room_names: Any = None
    fights: int = 0
    hp_loss_sum: float = 0.0
    unblocked_dmg: int = 0
    turns: int = 0
    potions_by_room: Counter = field(default_factory=Counter)
    _fight: tuple[int, ...] | None = None
    _hp0: tuple[int, int] = (0, 0)
    _hp_last: int = 0
    _turn: tuple[int, ...] | None = None
    _turn_last_unblocked: int = 0

    @staticmethod
    def _team_hp(frame: Any) -> tuple[int, int]:
        from spire.schema import SeatCol

        st = frame.table(Table.SEATS)
        return int(st[:, int(SeatCol.HP)].clip(min=0).sum()), int(st[:, int(SeatCol.MAX_HP)].sum())

    @staticmethod
    def _unblocked(frame: Any) -> int:
        from spire.schema import IntentCol, SeatCol

        ct, it, st = frame.table(Table.CREATURES), frame.table(Table.INTENTS), frame.table(Table.SEATS)
        n = len(st)
        alive = {
            r
            for r in range(len(ct))
            if int(ct[r, int(CreatureCol.KIND)]) == int(CreatureKind.ENEMY)
            and int(ct[r, int(CreatureCol.ALIVE)]) != 0
        }
        dmg = [0] * n
        cols = (IntentCol.DMG_SEAT0, IntentCol.DMG_SEAT1, IntentCol.DMG_SEAT2, IntentCol.DMG_SEAT3)
        for irow in it:
            if int(irow[int(IntentCol.OWNER_ROW)]) in alive:
                hits = max(1, int(irow[int(IntentCol.HITS)]))
                for k in range(min(n, 4)):
                    dmg[k] += max(0, int(irow[int(cols[k])])) * hits
        return sum(
            max(0, dmg[k] - int(st[k, int(SeatCol.BLOCK)]))
            for k in range(n)
            if int(st[k, int(SeatCol.ALIVE)]) != 0
        )

    def _close_turn(self) -> None:
        if self._turn is not None:
            self.turns += 1
            self.unblocked_dmg += self._turn_last_unblocked
        self._turn = None

    def _close_fight(self) -> None:
        self._close_turn()
        if self._fight is not None and self._hp0[1] > 0:
            self.fights += 1
            self.hp_loss_sum += (self._hp0[0] - self._hp_last) / self._hp0[1]
        self._fight = None

    def update(self, frame: Any, host_action: int) -> None:
        g = frame.gvals
        if int(g[int(G.KIND)]) == int(Kind.COMBAT):
            fight = (int(g[int(G.ACT_INDEX)]), int(g[int(G.TOTAL_FLOOR)]), int(g[int(G.COMBATS_WON)]))
            if fight != self._fight:
                self._close_fight()
                self._fight, self._hp0 = fight, self._team_hp(frame)
            self._hp_last = self._team_hp(frame)[0]
            turn = (*fight, int(g[int(G.COMBAT_ROUND)]))
            if turn != self._turn:
                self._close_turn()
                self._turn = turn
            self._turn_last_unblocked = self._unblocked(frame)
        elif int(g[int(G.IN_COMBAT)]) == 0:
            self._close_fight()
        acts = frame.actions
        if 0 <= int(host_action) < len(acts) and int(acts[int(host_action), int(ActionCol.VERB)]) == int(
            Verb.USE_POTION
        ):
            rid = int(g[int(G.ROOM_TYPE)])
            name = (
                self.room_names[rid]
                if self.room_names is not None and rid < len(self.room_names)
                else str(rid)
            )
            self.potions_by_room[name] += 1

    def finish(self) -> dict[str, Any]:
        self._close_fight()
        return {
            "fights": self.fights,
            "fight_hp_loss_frac_sum": self.hp_loss_sum,
            "unblocked_dmg_sum": self.unblocked_dmg,
            "player_turns": self.turns,
            "potions_by_room": dict(self.potions_by_room),
        }
