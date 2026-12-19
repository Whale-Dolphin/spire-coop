"""Multiplayer-local static card/potion/power/monster classifier built from `catalog.json` + `vocab.json`.

Maintained exclusively under `mopd_sh/multiplayer/` so `spirenet/` (used by M1 teachers)
is NEVER modified. Fixes known omissions in `spire/habit.py`:
  - `card_weak_one` missed 6 cards using generic `"Power"` var or X-cost:
    `HOBBLING_SHOT`, `MALAISE`, `NAIL`, `PUTREFY`, `THE_EMPRESS`, `UPPERCUT`.
  - `ALLY_GUARD_CARDS` missed `DEMONIC_SHIELD` and `CONSTELLATION`.

Used by:
  - `mp_student.py` (zero-init collaboration summary layers: `ally_combat_summary_proj`,
    `wait_synergy_proj`, `enemy_mp_scale_proj`, `seat_deck_profile_proj`)
  - `eval_mp_zeroshot.py` & `eval_mp_m2_gate.py` (6 collaboration telemetry metrics)
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping

import numpy as np

from spire.vocab import Catalog, Vocab

_BB_RE = re.compile(r"\[/?[a-zA-Z0-9_=#-]+\]")

# Explicit card/potion sub-category name sets (aligned with ANALYSIS_mp_coop_buffs_debuffs_20261209.md §1)
ALLY_GUARD_CARD_NAMES: frozenset[str] = frozenset(
    {"LIFT", "INTERCEPT", "DEMONIC_SHIELD", "CONSTELLATION", "FADE"}
)
ALLY_TURN_RESOURCE_CARD_NAMES: frozenset[str] = frozenset(
    {"BELIEVE_IN_YOU", "CONSTELLATION", "TUTOR", "LARGESSE", "COORDINATE", "CONCOCT", "ENRAPTURE"}
)
ALLY_TURN_ATK_CARD_NAMES: frozenset[str] = frozenset(
    {"COORDINATE", "CONCOCT", "ENRAPTURE"}
)
ALLY_PERM_ATK_CARD_NAMES: frozenset[str] = frozenset({"BLAZE"})

POTION_GUARD_NAMES: frozenset[str] = frozenset(
    {"BLOCK_POTION", "SHIP_IN_A_BOTTLE", "FORTIFIER", "HEART_OF_IRON", "GHOST_IN_A_JAR", "LUCKY_TONIC", "BONE_BREW"}
)
POTION_HEAL_NAMES: frozenset[str] = frozenset(
    {"BLOOD_POTION", "REGEN_POTION", "FRUIT_JUICE", "AMBERGRIS"}
)
POTION_TURN_RESOURCE_NAMES: frozenset[str] = frozenset(
    {"ENERGY_POTION", "CURE_ALL", "RADIANT_TINCTURE", "STAR_POTION", "CLARITY", "SWIFT_POTION", "GAMBLERS_BREW"}
)
POTION_TURN_ATK_NAMES: frozenset[str] = frozenset(
    {"FLEX_POTION", "DUPLICATOR", "GIGANTIFICATION_POTION", "ATTACK_POTION"}
)
POTION_ENEMY_DEBUFF_NAMES: frozenset[str] = frozenset(
    {"VULNERABLE_POTION", "WEAK_POTION", "POTION_OF_BINDING", "SHACKLING_POTION", "BEETLE_JUICE", "POISON_POTION", "POTION_OF_DOOM", "POWDERED_DEMISE"}
)

# Non-applying synergy cards mentioning Vulnerable/Weak in text (must NOT be classified as appliers)
_VULN_SYNERGY_ONLY_NAMES: frozenset[str] = frozenset(
    {"BULLY", "COLOSSUS", "CRUELTY", "DISMANTLE", "DEBILITATE"}
)
_WEAK_SYNERGY_ONLY_NAMES: frozenset[str] = frozenset(
    {"DEBILITATE", "TRACKING", "DOUBT"}
)


def _strip_bb(text: str) -> str:
    return _BB_RE.sub("", text or "").replace("\n", " ").strip()


def _var_to_power_name(vkey: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", vkey)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).upper()


@dataclass(frozen=True)
class MpCoopCatalog:
    """Static multiplayer card/potion/power/monster lookup tables."""

    card_vocab_size: int
    monster_vocab_size: int

    # Card vocab ID sets
    vuln_apply_cards: frozenset[int]
    weak_apply_cards: frozenset[int]
    other_debuff_cards: frozenset[int]
    attack_cards: frozenset[int]
    zero_or_multihit_attack_cards: frozenset[int]
    team_buff_cards: frozenset[int]
    any_ally_cards: frozenset[int]
    all_allies_cards: frozenset[int]
    ally_guard_cards: frozenset[int]
    ally_turn_resource_cards: frozenset[int]
    ally_turn_atk_cards: frozenset[int]
    mp_only_cards: frozenset[int]

    # Potion vocab ID sets
    potion_guard: frozenset[int]
    potion_heal: frozenset[int]
    potion_turn_resource: frozenset[int]
    potion_turn_atk: frozenset[int]
    potion_enemy_debuff: frozenset[int]

    # Power vocab IDs (-1 if absent)
    vuln_power_id: int
    weak_power_id: int
    artifact_power_id: int

    # Vectorized dense lookup arrays for mp_student.py
    card_is_vuln: np.ndarray            # bool[card_vocab_size]
    card_is_weak: np.ndarray            # bool[card_vocab_size]
    card_is_other_debuff: np.ndarray    # bool[card_vocab_size]
    card_is_attack: np.ndarray          # bool[card_vocab_size]
    card_is_zero_or_multi_atk: np.ndarray  # bool[card_vocab_size]
    card_is_team_buff: np.ndarray       # bool[card_vocab_size]
    monster_solo_hp_a8: np.ndarray      # float32[monster_vocab_size] (fallback 50.0)


def build_mp_coop_catalog(vocab: Vocab | None, catalog: Catalog | None) -> MpCoopCatalog:
    """Build `MpCoopCatalog` from `(Vocab, Catalog)` using dual `vars + text` parsing."""
    card_n = int(vocab.size("card")) if (vocab is not None and "card" in vocab) else 1024
    mon_n = int(vocab.size("monster")) if (vocab is not None and "monster" in vocab) else 256

    vuln_apply: set[int] = set()
    weak_apply: set[int] = set()
    other_debuff: set[int] = set()
    attack_set: set[int] = set()
    zero_or_multi_atk: set[int] = set()
    team_buff: set[int] = set()
    any_ally: set[int] = set()
    all_allies: set[int] = set()
    ally_guard: set[int] = set()
    ally_turn_res: set[int] = set()
    ally_turn_atk: set[int] = set()
    mp_only: set[int] = set()

    power_type_by_name: dict[str, str] = {}
    if vocab is not None and catalog is not None and "power" in vocab:
        p_entries = catalog.entries.get("power", {})
        for pid, pdata in p_entries.items():
            if isinstance(pdata, Mapping):
                pname = vocab.name("power", int(pid))
                power_type_by_name[pname] = str(pdata.get("type", ""))

    if vocab is not None and catalog is not None and "card" in vocab:
        c_entries = catalog.entries.get("card", {})
        for cid_raw, levels in c_entries.items():
            cid = int(cid_raw)
            if not (0 <= cid < card_n):
                continue
            lv0 = levels[0] if isinstance(levels, list) and levels else levels
            lv1 = levels[1] if (isinstance(levels, list) and len(levels) > 1) else lv0
            if not isinstance(lv0, Mapping):
                continue
            cname = vocab.name("card", cid)
            txt0 = _strip_bb(str(lv0.get("text", "")))
            txt1 = _strip_bb(str(lv1.get("text", ""))) if isinstance(lv1, Mapping) else txt0
            txt_both = txt0 + " " + txt1
            txt_l = txt_both.lower()
            tt = str(lv0.get("target_type", ""))
            mp_c = str(lv0.get("multiplayer_constraint", "None"))
            ctype = str(lv0.get("type", ""))
            cost = int(lv0.get("energy_cost", -1) if lv0.get("energy_cost") is not None else -1)

            pvars: dict[str, Any] = {}
            for lv in (lv0, lv1):
                if not isinstance(lv, Mapping):
                    continue
                for vk, vd in (lv.get("vars") or {}).items():
                    if isinstance(vd, Mapping) and (vd.get("var_class") == "PowerVar" or str(vk).endswith("Power")):
                        pvars.setdefault(str(vk), vd.get("base"))

            # Attack & zero/multi-hit attack
            if ctype == "Attack":
                attack_set.add(cid)
                vdict0 = lv0.get("vars") or {}
                is_multi = (
                    ("Repeat" in vdict0)
                    or ("Hits" in vdict0)
                    or bool(re.search(r"\b(?:2|3|4|5|6|x)\s+times\b|twice|hit[s]?\s+(?:2|3|4|5|all)", txt_l))
                )
                if cost == 0 or is_multi:
                    zero_or_multi_atk.add(cid)

            # Vulnerable & Weak appliers (dual PowerVar + text, excludes self-only & synergy-only)
            has_vuln = ("VulnerablePower" in pvars) or bool(re.search(r"\bVulnerable\b", txt_both))
            has_weak = ("WeakPower" in pvars) or bool(re.search(r"\bWeak\b", txt_both))
            vuln_self_only = has_vuln and tt == "Self" and ("enemy" not in txt_l and "enemies" not in txt_l)
            weak_self_only = has_weak and tt == "Self" and ("enemy" not in txt_l and "enemies" not in txt_l)
            if has_vuln and (not vuln_self_only) and (cname not in _VULN_SYNERGY_ONLY_NAMES):
                vuln_apply.add(cid)
            if has_weak and (not weak_self_only) and (cname not in _WEAK_SYNERGY_ONLY_NAMES):
                weak_apply.add(cid)

            # Other enemy debuffs (T1/T2/T3: FLANKING, KNOCKDOWN, TAG_TEAM, GANG_UP, DEBILITATE, MISERY, WHISTLE, Str-down, Poison, Doom)
            enemy_target = tt in ("AnyEnemy", "AllEnemies", "RandomEnemy") or ("enemy" in txt_l or "enemies" in txt_l)
            is_other_deb = False
            if enemy_target:
                for vk, base_v in pvars.items():
                    if vk in ("VulnerablePower", "WeakPower"):
                        continue
                    pn = _var_to_power_name(vk)
                    if power_type_by_name.get(pn) == "Debuff":
                        is_other_deb = True
                        break
                    if vk == "StrengthPower" and ("lose" in txt_l or "loses" in txt_l or (base_v is not None and float(base_v) < 0)):
                        is_other_deb = True
                        break
                if not is_other_deb and re.search(
                    r"enemy loses .*strength|enemies lose .*strength|\bpoison\b|\bdoom\b|\bfrail\b|"
                    r"\bdebilitate\b|\bflanking\b|double damage from other players|next attack .* played by another player|"
                    r"\bstun\b|\bstunned\b|spread .*debuff|copy .*debuff",
                    txt_l,
                ):
                    is_other_deb = True
            if cname in ("FLANKING", "KNOCKDOWN", "TAG_TEAM", "GANG_UP", "DEBILITATE", "MISERY", "WHISTLE"):
                is_other_deb = True
            if is_other_deb:
                other_debuff.add(cid)

            # Team buffs & MultiplayerOnly cards
            if mp_c == "MultiplayerOnly":
                mp_only.add(cid)
                if tt == "AnyAlly":
                    any_ally.add(cid)
                    team_buff.add(cid)
                elif tt == "AllAllies":
                    all_allies.add(cid)
                    team_buff.add(cid)
                elif tt == "Self":
                    team_buff.add(cid)
            if cname in ALLY_GUARD_CARD_NAMES:
                ally_guard.add(cid)
            if cname in ALLY_TURN_RESOURCE_CARD_NAMES:
                ally_turn_res.add(cid)
            if cname in ALLY_TURN_ATK_CARD_NAMES:
                ally_turn_atk.add(cid)

    def _resolve_names(cat_name: str, names: frozenset[str]) -> frozenset[int]:
        if vocab is None or cat_name not in vocab:
            return frozenset()
        idx = vocab[cat_name].index
        return frozenset(int(idx[n]) for n in names if n in idx)

    pot_guard = _resolve_names("potion", POTION_GUARD_NAMES)
    pot_heal = _resolve_names("potion", POTION_HEAL_NAMES)
    pot_turn_res = _resolve_names("potion", POTION_TURN_RESOURCE_NAMES)
    pot_turn_atk = _resolve_names("potion", POTION_TURN_ATK_NAMES)
    pot_enemy_deb = _resolve_names("potion", POTION_ENEMY_DEBUFF_NAMES)

    vuln_pid = int(vocab["power"].index.get("VULNERABLE_POWER", -1)) if (vocab is not None and "power" in vocab) else -1
    weak_pid = int(vocab["power"].index.get("WEAK_POWER", -1)) if (vocab is not None and "power" in vocab) else -1
    art_pid = int(vocab["power"].index.get("ARTIFACT_POWER", -1)) if (vocab is not None and "power" in vocab) else -1

    # Dense numpy buffers
    c_vuln = np.zeros(card_n, dtype=np.bool_)
    c_weak = np.zeros(card_n, dtype=np.bool_)
    c_odeb = np.zeros(card_n, dtype=np.bool_)
    c_atk = np.zeros(card_n, dtype=np.bool_)
    c_zma = np.zeros(card_n, dtype=np.bool_)
    c_tbuf = np.zeros(card_n, dtype=np.bool_)
    for cid in vuln_apply:
        c_vuln[cid] = True
    for cid in weak_apply:
        c_weak[cid] = True
    for cid in other_debuff:
        c_odeb[cid] = True
    for cid in attack_set:
        c_atk[cid] = True
    for cid in zero_or_multi_atk:
        c_zma[cid] = True
    for cid in team_buff:
        c_tbuf[cid] = True

    mon_hp = np.full(mon_n, 50.0, dtype=np.float32)
    if catalog is not None:
        for mid_raw, mdata in catalog.entries.get("monster", {}).items():
            mid = int(mid_raw)
            if not (0 <= mid < mon_n) or not isinstance(mdata, Mapping):
                continue
            if bool(mdata.get("hp_sentinel", False)):
                mon_hp[mid] = 9999.0
                continue
            lo = mdata.get("hp_min_a8") or mdata.get("hp_min") or 50.0
            hi = mdata.get("hp_max_a8") or mdata.get("hp_max") or lo
            avg = 0.5 * (float(lo) + float(hi))
            mon_hp[mid] = float(max(1.0, avg))

    return MpCoopCatalog(
        card_vocab_size=card_n,
        monster_vocab_size=mon_n,
        vuln_apply_cards=frozenset(vuln_apply),
        weak_apply_cards=frozenset(weak_apply),
        other_debuff_cards=frozenset(other_debuff),
        attack_cards=frozenset(attack_set),
        zero_or_multihit_attack_cards=frozenset(zero_or_multi_atk),
        team_buff_cards=frozenset(team_buff),
        any_ally_cards=frozenset(any_ally),
        all_allies_cards=frozenset(all_allies),
        ally_guard_cards=frozenset(ally_guard),
        ally_turn_resource_cards=frozenset(ally_turn_res),
        ally_turn_atk_cards=frozenset(ally_turn_atk),
        mp_only_cards=frozenset(mp_only),
        potion_guard=pot_guard,
        potion_heal=pot_heal,
        potion_turn_resource=pot_turn_res,
        potion_turn_atk=pot_turn_atk,
        potion_enemy_debuff=pot_enemy_deb,
        vuln_power_id=vuln_pid,
        weak_power_id=weak_pid,
        artifact_power_id=art_pid,
        card_is_vuln=c_vuln,
        card_is_weak=c_weak,
        card_is_other_debuff=c_odeb,
        card_is_attack=c_atk,
        card_is_zero_or_multi_atk=c_zma,
        card_is_team_buff=c_tbuf,
        monster_solo_hp_a8=mon_hp,
    )


__all__ = [
    "ALLY_GUARD_CARD_NAMES",
    "ALLY_PERM_ATK_CARD_NAMES",
    "ALLY_TURN_ATK_CARD_NAMES",
    "ALLY_TURN_RESOURCE_CARD_NAMES",
    "MpCoopCatalog",
    "POTION_ENEMY_DEBUFF_NAMES",
    "POTION_GUARD_NAMES",
    "POTION_HEAL_NAMES",
    "POTION_TURN_ATK_NAMES",
    "POTION_TURN_RESOURCE_NAMES",
    "build_mp_coop_catalog",
]
