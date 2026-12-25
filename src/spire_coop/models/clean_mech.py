"""Clean General Mech Feature Module for SpireToE2EStudent (Zero Hardcoded Entity-Name Patches).

Implements strictly the KEPT sub-features from `native_encoding_design.md` Table 1.5b:
  1. Power Amount discrete buckets [-4..-1, 0..16, >16, <-4] + exact 0/1/2/<0 flags +
     localization/catalog auto-parsed 20d Power tags (BBCode stripped, proper regexes, NO hardcoded power-name whitelist).
  2. Var discrete small-integer buckets [0..16, >16, <0] + generic `Calculated*` prefix flag.
  3. Forecast multi-hit fix: `dmg * max(hits, 1) * prob * 1e-4` + t+1/t+2 threat summary.
  4. Exact 16-step GPU/CPU Map DAG Path DP over `MAP_NODES` + `MAP_EDGES`.
  5. Shop budget (`symlog(max(0, gold-price))`, `price/gold`, `can_afford_plus_removal`) +
     localization auto-parsed 20d EventOption tags.
  6. Catalog auto-parsed Relic tags + trigger thresholds (BBCode stripped + catalog `vars` template substitution) +
     discrete counter boundary buckets (NO 11-relic override whitelist).
  7. Table-computed class resource & lethal features:
     - Defect Orbs (all 19 `shared.orb_b` named columns: Frost/Lightning/Dark/Plasma/Glass passive/evoke,
       `front_evoke`, `front_dark_evo`, `front_frost_evo`, `last_orb_evo`, `front_is_{f,l,d,p,g}`,
       overflow evoke block/energy, block+frost save, exact `_dark_orb_fix` stable-order target & text-parsed
       damage-cap/negation mitigation)
     - Necrobinder / general Pets (generic `CreatureKind.PET` alive/HP/incoming_after_pet, Doom/passive/next-turn lethals)
     - Fool Arrows (Retrieved/Away/Destroyed + 8-dim discrete emb) + 8-state Melody emb + `shoot_gt_arr` + `PUB_FOE_PASSIVE.STUCK_ARROWS`
     - Regent Stars / Stars gained this turn
     - Potion belt counts / fullness / usability
  8. Generalized all-6-class 0-hop Deck Set-Density (weighted by `CardCol.COUNT` across `Zone.DECK` OOC
     and combat piles in combat) using strictly `catalog.json` auto-parsed card tags/vars/text
     (NO `FOOL_CARD_POOL` gate, NO 22-card `TAROT_CARDS`, NO hand-written card-name lists, NO `F_FIX_*` bits).

All column accesses go strictly through `layout.slot(...)` or explicit named constants verified against `shared.orb_b` (19 cols).
All operations use static tensor shapes (no Python loops over batch elements, no `.item()`),
compatible with CPU, CUDA, `torch.compile`, and CUDA graphs.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor, nn

from spire.relic_mech import (
    M_CARD_LIMIT_HARD,
    M_CARD_LIMIT_LE,
    M_CNT_ATTACK_PERSIST,
    M_CNT_ATTACK_TURN,
    M_CNT_CARD_PERSIST,
    M_CNT_CARD_TURN,
    M_CNT_COMBAT,
    M_CNT_SKILL_PERSIST,
    M_CNT_SKILL_TURN,
    M_CNT_TURN,
    M_CONSERVE_BLOCK,
    M_CONSERVE_ENERGY,
    M_DECK_ADD_ONGOING,
    M_EMPTY_HAND,
    M_END_BLOCK,
    M_HAS_THRESH,
    M_NO_ATTACK,
    M_ON_CHEST,
    M_ON_DISCARD,
    M_ON_EXHAUST,
    M_ON_POTION,
    M_ON_REST,
    M_ON_SHOP,
    M_ON_SHUFFLE,
    M_ON_UNKNOWN,
    M_RETAIN_HAND,
    M_REWARD_BLOCK,
    M_REWARD_DMG,
    M_REWARD_DRAW,
    M_REWARD_ENERGY,
    M_REWARD_HEAL,
    M_THRESH_NORM,
    N_RELIC_MECH,
    S_ARR_AVAIL,
    S_BLOCK,
    S_GOLD,
    S_HP,
    S_MAXHP,
    S_MELODY,
    S_ORB_CAP,
    S_POT_SLOTS,
    S_STARS,
    S_STARS_G,
    MechSlots,
    build_mech_shared,
    build_orb_type_table,
)
from spire.schema import (
    ArrowCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    ForecastCol,
    G,
    HandFlag,
    ItemZone,
    Kind,
    MapNodeCol,
    MapNodeFlag,
    MapNodeState,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionCol,
    PotionFlag,
    PowerCol,
    PubFoePassiveCol,
    PubRunCol,
    RelicCol,
    RelicFlag,
    VarCol,
    Zone,
)
from spire.tactical_mech import (
    D_PW_AMT_EMB,
    FORECAST_IN_DIM,
    MAP_DP_DIM,
    MAP_DP_STEPS,
    N_EVENT_MECH,
    N_POWER_MECH,
    N_PW_AMT_BUCKETS,
    PW_ARTIFACT,
    PW_BLOCK_PERSIST,
    PW_CARD_LIMIT,
    PW_COUNTDOWN,
    PW_DOT,
    PW_DRAW_SYNERGY,
    PW_EVERY_N,
    PW_EXHAUST_SYNERGY,
    PW_EXPIRE_DEBUFF,
    PW_FREE_CARD,
    PW_IS_BUFF,
    PW_IS_COUNTER,
    PW_IS_DEBUFF,
    PW_IS_SINGLE,
    PW_NEGATE_DMG,
    PW_ORB_SYNERGY,
    PW_REPLAY_NEXT,
    PW_REVIVE_SPLIT,
    PW_STAT_SCALE,
    PW_THORNS,
    load_localization_tables,
    parse_event_option_mech,
)
from spire.tokenize import SYMLOG_CLIP, Ent, TokenLayout
from spire.vocab import Catalog

CLEAN_MECH_INIT_SEED = 0x434C4E4D  # "CLNM"

# --------------------------------------------------------------------------- Named Columns of `shared.orb_b` (19 cols, matching spire/relic_mech.py:399-427)

ORB_N = 0
ORB_N_FROST = 1
ORB_N_LIGHT = 2
ORB_N_DARK = 3
ORB_N_PLAS = 4
ORB_N_GLASS = 5
ORB_FROST_PAS = 6
ORB_LIGHT_PAS = 7
ORB_DARK_EVO_TOT = 8
ORB_GLASS_PAS = 9
ORB_FRONT_FROST = 10
ORB_FRONT_LIGHT = 11
ORB_FRONT_DARK = 12
ORB_FRONT_PLAS = 13
ORB_FRONT_GLASS = 14
ORB_FRONT_EVO = 15
ORB_FRONT_DARK_EVO = 16
ORB_FRONT_FROST_EVO = 17
ORB_LAST_EVO = 18
ORB_B_COLS = 19

# Named columns of `power_mitig_tbl` (pure text-parsed damage negation/cap flags for exact `_dark_orb_fix`)
PMIT_INTANGIBLE = 0     # reduce all damage taken and hp loss to 1
PMIT_BUFFER = 1         # prevent next time(s) you would lose hp
PMIT_SLIPPERY = 2       # next time(s) owner loses hp, only loses 1 hp instead
PMIT_HARD_TO_KILL = 3   # reduce all hp lost to {amount} (strictly positive amount)
PMIT_HARDENED_SHELL = 4 # cannot lose more than {amount} hp each turn (amount >= 0)
N_POWER_MITIG = 5

# --------------------------------------------------------------------------- Explicit Feature Manifest (for parity tests vs Table 1.5b)

DROPPED_TEACHER_FEATURES: tuple[str, ...] = (
    "tactical_mech:hardcoded_entity_globals",
    "relic_mech:hardcoded_11_relic_overrides",
    "class_mech:hardcoded_single_card_relic_globals",
    "fool_mech:handwritten_card_name_tables",
    "fool_mech:f_fix_false_cancellation_bits",
    "fool_mech:hardcoded_9_power_globals_and_impaled_123",
)

KEPT_GENERAL_FEATURES: tuple[str, ...] = (
    "protocol:forecast_and_grouping",
    "protocol:calc_turn_foe_route_and_ahead",
    "protocol:structured_obs_aoe_var_and_struct_ref",
    "protocol:public_inputs_v2_tables_21_26_and_relic_armed",
    "tactical_mech:power_amount_discrete_buckets",
    "tactical_mech:forecast_multihit_fix",
    "tactical_mech:map_dag_16step_path_dp",
    "tactical_mech:shop_budget_generic",
    "tactical_mech:auto_parsed_power_and_event_tags",
    "relic_mech:auto_parsed_relic_tags_thresh_and_counter_buckets",
    "class_mech:var_discrete_buckets_and_calculated_prefix",
    "class_mech:table_computed_resources_and_lethals",
    "class_mech:auto_parsed_card_and_potion_tags",
    "fool_mech:generalized_6class_deck_set_density",
)

# --------------------------------------------------------------------------- Dimensions

N_CLEAN_CARD_MECH = 32
N_CLEAN_CARD_LIVE = 4
CARD_IN_DIM = N_CLEAN_CARD_MECH + N_CLEAN_CARD_LIVE  # 36

N_CLEAN_POTION_MECH = 12
N_CLEAN_POTION_LIVE = 4
POTION_IN_DIM = N_CLEAN_POTION_MECH + N_CLEAN_POTION_LIVE  # 16

D_VAR_VAL_EMB = 16
N_VAR_VAL_BUCKETS = 19  # 0..16, 17=(>16), 18=(<0)
N_VAR_FLAGS = 6
VAR_IN_DIM = D_VAR_VAL_EMB + N_VAR_FLAGS  # 22

POWER_IN_DIM = N_POWER_MECH + D_PW_AMT_EMB + 6  # 42
OPTION_IN_DIM = N_EVENT_MECH + 6  # 26
CREATURE_IN_DIM = 9  # pet_alive, pet_hp, doom_ratio, doom_lethal, poison_lethal, end_pass_lethal, next_pass_lethal, stuck_arrows, hp_ratio

N_RELIC_LIVE = 12
RELIC_IN_DIM = N_RELIC_MECH + N_RELIC_LIVE  # 44

D_ARROW_EMB = 8
D_MELODY_EMB = 8
N_GLOBAL_RES = 52  # 22 orb + 6 pet/doom + 10 arrow/melody + 8 star/potion/shop + 6 forecast
N_DECK_DENSITY = N_CLEAN_CARD_MECH  # 32
GLOBAL_IN_DIM = N_GLOBAL_RES + D_ARROW_EMB + D_MELODY_EMB + N_DECK_DENSITY  # 100

# Card channel indices (32 generic channels, zero hardcoded card names!)
CC_SHIV_GEN = 0
CC_SHIV_PAYOFF = 1
CC_POISON = 2
CC_DISCARD_SYN = 3
CC_EXHAUST_SYN = 4
CC_ORB_CHANNEL = 5
CC_ORB_EVOKE = 6
CC_ORB_FOCUS = 7
CC_ORB_SLOT = 8
CC_FROST = 9
CC_LIGHTNING = 10
CC_DARK = 11
CC_PLASMA = 12
CC_PET_ATK = 13
CC_PET_SUMMON = 14
CC_DOOM = 15
CC_FORGE = 16
CC_STAR_GEN = 17
CC_STAR_SPEND = 18
CC_FOOL_SHOOT = 19
CC_FOOL_WAH = 20
CC_FOOL_CHO = 21
CC_FOOL_KI = 22
CC_FOOL_AIM = 23
CC_FOOL_DISLODGE = 24
CC_FOOL_IMPALED = 25
CC_FOOL_STRETCH = 26
CC_FOOL_SADNESS = 27
CC_FOOL_JOY = 28
CC_FOOL_MELODY = 29
CC_FOOL_TAROT = 30
CC_DYNAMIC_SCALE = 31

_BBCODE_RE = re.compile(r"\[/?[a-zA-Z0-9_=#-]+\]")
_PLURAL_TMPL_RE = re.compile(r"\{([A-Za-z0-9_]+):plural:([^{}|]*)\|([^{}]*)\}")
_SIMPLE_TMPL_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")


def strip_bbcode(text: str) -> str:
    """Remove STS2 localization BBCode tags like `[gold]...[/gold]`, `[blue]3[/blue]`."""
    return _BBCODE_RE.sub("", text or "")


def render_template_vars(text: str, vars_map: Mapping[str, float]) -> str:
    """Strip BBCode and substitute catalog `vars` placeholders (`{Cards}`, `{Combats:plural:combat|{} combats}`)."""
    clean = strip_bbcode(text)
    if not vars_map:
        return clean

    def _repl_plural(m: re.Match[str]) -> str:
        k, sg, pl = m.group(1), m.group(2), m.group(3)
        if k not in vars_map:
            return m.group(0)
        val = int(round(vars_map[k]))
        chosen = sg if val == 1 else pl
        return chosen.replace("{}", str(val))

    def _repl_simple(m: re.Match[str]) -> str:
        k = m.group(1)
        if k not in vars_map:
            return m.group(0)
        val = vars_map[k]
        return str(int(round(val))) if abs(val - round(val)) < 1e-6 else str(val)

    # First strip BBCode inside plural branches (already stripped globally above), then substitute
    out = _PLURAL_TMPL_RE.sub(_repl_plural, clean)
    out = _SIMPLE_TMPL_RE.sub(_repl_simple, out)
    return out


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _opt_id(vocab: Any, cat: str, name: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return -1
    return int(vocab[cat].index.get(name, -1))


# --------------------------------------------------------------------------- Pure Auto-Parsed Catalog/Localization Tables (ZERO Hardcoded Entity Name Lists)


def parse_clean_card_mech(rec: Mapping[str, Any], loc_text: str = "") -> np.ndarray:
    """Parse one catalog.json card record (level 0) into 32 generic mechanism channels.
    Uses ONLY structured `tags`, `vars`, `star_cost`, `orb_evoke_type`, and BBCode-stripped English text keywords."""
    vec = np.zeros(N_CLEAN_CARD_MECH, dtype=np.float32)
    raw_txt = str(loc_text or rec.get("text") or "")
    tl = strip_bbcode(raw_txt).lower()
    tags = {str(t) for t in (rec.get("tags") or ())}
    vns = set((rec.get("vars") or {}).keys()) if isinstance(rec.get("vars"), Mapping) else set()

    if "Shivs" in vns or ("shiv" in tl and ("add" in tl or "create" in tl or "into your hand" in tl)):
        vec[CC_SHIV_GEN] = 1.0
    if "CalculatedShivs" in vns or ("shiv" in tl and ("play" in tl or "deal" in tl or "more damage" in tl)):
        vec[CC_SHIV_PAYOFF] = 1.0
    if "PoisonPower" in vns or "poison" in tl:
        vec[CC_POISON] = 1.0
    if "discard" in tl and ("whenever" in tl or "if this card is discarded" in tl or "for each" in tl):
        vec[CC_DISCARD_SYN] = 1.0
    if "exhaust" in tl and ("whenever" in tl or "for each" in tl or "from your" in tl):
        vec[CC_EXHAUST_SYN] = 1.0
    if "channel" in tl or "CalculatedChannels" in vns:
        vec[CC_ORB_CHANNEL] = 1.0
    if "evoke" in tl or str(rec.get("orb_evoke_type") or "None") != "None":
        vec[CC_ORB_EVOKE] = 1.0
    if "FocusPower" in vns or "CalculatedFocus" in vns or "focus" in tl:
        vec[CC_ORB_FOCUS] = 1.0
    if "orb slot" in tl:
        vec[CC_ORB_SLOT] = 1.0
    if "frost" in tl:
        vec[CC_FROST] = 1.0
    if "lightning" in tl:
        vec[CC_LIGHTNING] = 1.0
    if "dark" in tl and ("orb" in tl or "channel" in tl):
        vec[CC_DARK] = 1.0
    if "plasma" in tl:
        vec[CC_PLASMA] = 1.0
    if "OstyAttack" in tags or "OstyDamage" in vns or ("osty" in tl and "damage" in tl):
        vec[CC_PET_ATK] = 1.0
    if "Summon" in vns or "summon" in tl:
        vec[CC_PET_SUMMON] = 1.0
    if "DoomPower" in vns or "CalculatedDoom" in vns or "doom" in tl:
        vec[CC_DOOM] = 1.0
    if "Forge" in vns or "CalculatedForge" in vns or "forge" in tl:
        vec[CC_FORGE] = 1.0
    if "Stars" in vns or "StarsPerTurn" in vns or "StarNextTurnPower" in vns:
        vec[CC_STAR_GEN] = 1.0
    sc = rec.get("star_cost")
    if (isinstance(sc, (int, float)) and sc > 0) or bool(rec.get("star_x", False)):
        vec[CC_STAR_SPEND] = 1.0

    # Strict structured-tag Fool channels (0 false positives -> no F_FIX_* needed!)
    if "Shoot" in tags:
        vec[CC_FOOL_SHOOT] = 1.0
    if "Wah" in tags:
        vec[CC_FOOL_WAH] = 1.0
    if "Cho" in tags:
        vec[CC_FOOL_CHO] = 1.0
    if "Ki" in tags:
        vec[CC_FOOL_KI] = 1.0

    if "AimPower" in vns or "AimMultiplier" in vns or re.search(r"\baim\b", tl):
        vec[CC_FOOL_AIM] = 1.0
    if "dislodge" in tl or ("retrieve" in tl and "arrow" in tl):
        vec[CC_FOOL_DISLODGE] = 1.0
    if "impaled" in tl or "impale" in tl:
        vec[CC_FOOL_IMPALED] = 1.0
    if "StretchPower" in vns or "HiddenRootsPower" in vns or re.search(r"\bstretch\b", tl):
        vec[CC_FOOL_STRETCH] = 1.0
    if "Sadness" in vns or "EnnuiPower" in vns or re.search(r"\bsadness\b", tl):
        vec[CC_FOOL_SADNESS] = 1.0
    if "Joy" in vns or re.search(r"\bjoy\b", tl):
        vec[CC_FOOL_JOY] = 1.0
    if "melody" in tl:
        vec[CC_FOOL_MELODY] = 1.0
    if "tarot" in tl:
        vec[CC_FOOL_TAROT] = 1.0
    if any(v.startswith("Calculated") for v in vns) or re.search(r"for each|equal to|x times|costs.*less", tl):
        vec[CC_DYNAMIC_SCALE] = 1.0
    return vec


def parse_clean_power_mech(rec: Mapping[str, Any] | None, loc_text: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Parse one power purely from catalog metadata (`type`, `stack_type`) and BBCode-stripped localization text.
    Returns `(mech_vec[20], mitig_vec[5])`. Zero hardcoded power-name whitelists."""
    vec = np.zeros(N_POWER_MECH, dtype=np.float32)
    mit = np.zeros(N_POWER_MITIG, dtype=np.float32)
    raw_txt = loc_text or (str(rec.get("text") or "") if rec else "")
    tl = strip_bbcode(raw_txt).lower()
    ptype = str((rec or {}).get("type") or "")
    stype = str((rec or {}).get("stack_type") or "")

    if ptype == "Buff":
        vec[PW_IS_BUFF] = 1.0
    elif ptype == "Debuff":
        vec[PW_IS_DEBUFF] = 1.0
    if stype == "Single":
        vec[PW_IS_SINGLE] = 1.0
    elif stype == "Counter":
        vec[PW_IS_COUNTER] = 1.0

    # Pure text-parsed damage-cap / negation flags (also used for exact `_dark_orb_fix`)
    if re.search(r"reduce all damage taken and hp loss to 1", tl):
        mit[PMIT_INTANGIBLE] = 1.0
    if re.search(r"prevent the next .* you would lose hp", tl):
        mit[PMIT_BUFFER] = 1.0
    if re.search(r"only loses? 1 hp instead", tl):
        mit[PMIT_SLIPPERY] = 1.0
    if re.search(r"reduce all hp lost .* to \{amount\}", tl):
        mit[PMIT_HARD_TO_KILL] = 1.0
    if re.search(r"cannot lose more than \{amount\} hp", tl):
        mit[PMIT_HARDENED_SHELL] = 1.0

    if mit.any() or re.search(
        r"prevent.*(?:damage|lose hp)|reduce.*(?:damage|hp lost).*to\s+(?:1|\{amount\})|cannot lose more than|only loses? 1 hp",
        tl,
    ):
        vec[PW_NEGATE_DMG] = 1.0
    if re.search(r"negates?.*debuff|negate the next", tl):
        vec[PW_ARTIFACT] = 1.0
    if re.search(
        r"played (?:twice|an extra time|an additional time)|play.*twice|additional time|deal double damage|deals? double damage",
        tl,
    ):
        vec[PW_REPLAY_NEXT] = 1.0
    if re.search(r"costs?\}?\s+0\b|free to play|\bfree\b.*(?:card|attack|skill|power)", tl):
        vec[PW_FREE_CARD] = 1.0
    if re.search(
        r"cannot play more than|only play .* (?:card|skill|attack|power)|afflicted with bound",
        tl,
    ):
        vec[PW_CARD_LIMIT] = 1.0
    if re.search(
        r"every.*(?:card|energy|attack|skill)|hits? to dislodge|dislodged after you hit|"
        r"after \{cards\}|if you play \{card|first .* you play a 0",
        tl,
    ):
        vec[PW_EVERY_N] = 1.0
    if re.search(
        r"in\s+\{amount\}|after \{amount\} .* turns?|after \{\} turns|flee|escape the combat|"
        r"explode|hatches? after|awakens? upon",
        tl,
    ):
        vec[PW_COUNTDOWN] = 1.0
    if re.search(
        r"deal\s+\d+%?\s+less\s+damage|receive\s+(?:\d+%?|\{[^}]*\})%?\s+more\s+damage|"
        r"less\s+block|block gained from cards is reduced",
        tl,
    ):
        vec[PW_EXPIRE_DEBUFF] = 1.0
    if re.search(r"block is not removed|no longer discard your hand|\bretain\b", tl):
        vec[PW_BLOCK_PERSIST] = 1.0
    if re.search(
        r"whenever.*attacked|whenever you play.*take|deal.*damage back|"
        r"first time .* is hit each turn.*block",
        tl,
    ):
        vec[PW_THORNS] = 1.0
    if re.search(r"revive|respawn|reattach|\bsplit\b|\bminion\b", tl):
        vec[PW_REVIVE_SPLIT] = 1.0
    if re.search(
        r"\bstrength\b|\bdexterity\b|\bfocus\b|\bvigor\b|\baim\b|\bstretch\b|\bplating\b|"
        r"\bmetallicize\b|\bregen\b|increases?\}?\s+block gained from cards|"
        r"increases?\}?\s+(?:attack )?damage|shivs deal .* additional damage|next arrow deals .* more damage",
        tl,
    ):
        vec[PW_STAT_SCALE] = 1.0
    if re.search(
        r"start of (?:its|their|your|\{[^}]+\}'s) turn.*(?:lose|take).*(?:hp|damage)|"
        r"end of (?:its|their|your|\{[^}]+\}'s) turn.*(?:lose|take).*(?:hp|damage)|"
        r"has \{amount\} or less hp|\bpoison\b|\bdoom\b",
        tl,
    ):
        vec[PW_DOT] = 1.0
    if re.search(r"\borbs?\b|\bchannel\b|\bevoke\b|\bfrost\b|\blightning\b|\bplasma\b", tl):
        vec[PW_ORB_SYNERGY] = 1.0
    if "exhaust" in tl or re.search(r"whenever you gain block, deal|whenever you lose hp.*gain.*strength", tl):
        vec[PW_EXHAUST_SYNERGY] = 1.0
    if "draw" in tl or re.search(r"whenever you play a card.*(?:block|damage)", tl):
        vec[PW_DRAW_SYNERGY] = 1.0
    return vec, mit


def parse_clean_relic_mech(rec: Mapping[str, Any], loc_text: str = "") -> tuple[np.ndarray, int]:
    """Parse one catalog.json relic record strictly from BBCode-stripped, var-substituted English `text` and `vars`.
    Zero hardcoded relic names (N-P1-2 fixed: substitutes `{Cards}`, `{Turns}`, `{Combats}`, etc. first!)."""
    vec = np.zeros(N_RELIC_MECH, dtype=np.float32)
    raw_vars = rec.get("vars") or {}
    vs: dict[str, float] = {}
    if isinstance(raw_vars, Mapping):
        for k, v in raw_vars.items():
            if isinstance(v, Mapping) and isinstance(v.get("base"), (int, float)):
                vs[k] = float(v["base"])
            elif isinstance(v, (int, float)):
                vs[k] = float(v)

    rendered = render_template_vars(str(loc_text or rec.get("text") or ""), vs)
    tl = rendered.lower()

    if re.search(r"energy is now conserved|conserved between turns", tl):
        vec[M_CONSERVE_ENERGY] = 1.0
    if re.search(r"block.*persists|block is not removed|lose up to.*block", tl):
        vec[M_CONSERVE_BLOCK] = 1.0
    if re.search(r"retain.*hand|do not discard your hand|not discard.*hand", tl):
        vec[M_RETAIN_HAND] = 1.0

    if re.search(r"every time you play.*attacks?.*in a single turn|every\s+\d+(?:st|nd|rd|th)?\s+attacks?.*in a single turn", tl):
        vec[M_CNT_ATTACK_TURN] = 1.0
    elif re.search(r"every time you play.*attacks?|every\s+\d+(?:st|nd|rd|th)?\s+attacks?", tl):
        vec[M_CNT_ATTACK_PERSIST] = 1.0

    if re.search(r"every time you play.*skills?.*in a single turn|every\s+\d+(?:st|nd|rd|th)?\s+skills?.*in a single turn", tl):
        vec[M_CNT_SKILL_TURN] = 1.0
    elif re.search(r"every time you play.*skills?|every\s+\d+(?:st|nd|rd|th)?\s+skills?", tl):
        vec[M_CNT_SKILL_PERSIST] = 1.0

    if (
        re.search(
            r"every time you play.*cards?|every\s+\d+(?:st|nd|rd|th)?\s+cards?.*you play|"
            r"the\s+\d+(?:st|nd|rd|th)?\s+card you play",
            tl,
        )
        and not vec[M_CNT_ATTACK_TURN]
        and not vec[M_CNT_ATTACK_PERSIST]
        and not vec[M_CNT_SKILL_TURN]
        and not vec[M_CNT_SKILL_PERSIST]
    ):
        vec[M_CNT_CARD_TURN if ("in a single turn" in tl or "each turn" in tl) else M_CNT_CARD_PERSIST] = 1.0

    if re.search(r"or fewer.*card|at most.*card", tl):
        vec[M_CARD_LIMIT_LE] = 1.0
    if re.search(r"cannot play more than", tl):
        vec[M_CARD_LIMIT_HARD] = 1.0
    if re.search(r"do not play any attack|without playing.*attack", tl):
        vec[M_NO_ATTACK] = 1.0
    if re.search(r"no cards in.*hand", tl):
        vec[M_EMPTY_HAND] = 1.0
    if re.search(r"end a turn with at least.*block", tl):
        vec[M_END_BLOCK] = 1.0
    if (
        re.search(r"every.*turn|start of (?:your )?.*turn|end of turn", tl)
        and "first turn" not in tl
        and "start of each turn" not in tl
        and "end of each turn" not in tl
        and "end of your turn" not in tl
        and not vec[M_CNT_ATTACK_TURN]
        and not vec[M_CNT_SKILL_TURN]
        and not vec[M_CARD_LIMIT_LE]
    ):
        vec[M_CNT_TURN] = 1.0
    if re.search(r"add.*to your.*deck", tl) and not tl.lstrip().startswith("upon pickup"):
        vec[M_DECK_ADD_ONGOING] = 1.0
    if re.search(r"every.*combat|after.*combat|next.*combat", tl):
        vec[M_CNT_COMBAT] = 1.0
    if "discard" in tl:
        vec[M_ON_DISCARD] = 1.0
    if "exhaust" in tl:
        vec[M_ON_EXHAUST] = 1.0
    if "shuffle" in tl:
        vec[M_ON_SHUFFLE] = 1.0
    if "potion" in tl:
        vec[M_ON_POTION] = 1.0
    if "rest site" in tl or "campfire" in tl or re.search(r"\brest\b", tl):
        vec[M_ON_REST] = 1.0
    if "shop" in tl or "merchant" in tl:
        vec[M_ON_SHOP] = 1.0
    if "chest" in tl:
        vec[M_ON_CHEST] = 1.0
    if "unknown room" in tl:
        vec[M_ON_UNKNOWN] = 1.0
    if "heal" in tl or "Heal" in vs:
        vec[M_REWARD_HEAL] = 1.0
    if "energy" in tl or "Energy" in vs:
        vec[M_REWARD_ENERGY] = 1.0
    if "draw" in tl:
        vec[M_REWARD_DRAW] = 1.0
    if "damage" in tl or "Damage" in vs or "StrengthPower" in vs:
        vec[M_REWARD_DMG] = 1.0
    if "block" in tl or "Block" in vs or "DexterityPower" in vs:
        vec[M_REWARD_BLOCK] = 1.0

    # Pure auto-parsed integer trigger threshold N (zero hardcoded relic-name overrides!)
    thresh = 0
    for k in (
        "CardThreshold", "DamageTurn", "Turns", "Combats", "RemainingCombats", "Rooms",
        "Sacrifices", "ExhaustAmount", "OrbCount", "CombatCount", "Elites", "Stars", "Repeat",
    ):
        if k in vs and 1 <= int(vs[k]) <= 30:
            thresh = int(vs[k])
            break
    if thresh == 0 and "Cards" in vs and (
        vec[M_CNT_ATTACK_TURN] or vec[M_CNT_ATTACK_PERSIST] or vec[M_CNT_SKILL_TURN]
        or vec[M_CNT_SKILL_PERSIST] or vec[M_CNT_CARD_TURN] or vec[M_CNT_CARD_PERSIST]
        or vec[M_CARD_LIMIT_HARD] or vec[M_DECK_ADD_ONGOING]
        or re.search(r"first\s+\d+\s+card rewards|remove\s+\d+\s+cards?.*after each combat", tl)
    ):
        if 1 <= int(vs["Cards"]) <= 30:
            thresh = int(vs["Cards"])
    if thresh == 0 and "Relics" in vs and re.search(r"boss drops\s+\d+\s+relics?", tl):
        if 1 <= int(vs["Relics"]) <= 30:
            thresh = int(vs["Relics"])
    if thresh == 0:
        for pat in (
            r"(?:every|start of your|end of turn|the)\s+(\d+)(?:st|nd|rd|th)?\b",
            r"\((\d+)\s+times?\s+max\)",
            r"first\s+(\d+)\s+card rewards",
        ):
            m = re.search(pat, tl)
            if m and 1 <= int(m.group(1)) <= 30:
                thresh = int(m.group(1))
                break
    if thresh == 0 and "every other combat" in tl:
        thresh = 2

    if thresh > 0:
        vec[M_HAS_THRESH] = 1.0
        vec[M_THRESH_NORM] = min(float(thresh) / 10.0, 3.0)
    return vec, thresh


def parse_clean_potion_mech(rec: Mapping[str, Any], loc_text: str = "") -> np.ndarray:
    """Parse one potion strictly from catalog `vars`/`rarity` and BBCode-stripped localization text."""
    vec = np.zeros(N_CLEAN_POTION_MECH, dtype=np.float32)
    tl = strip_bbcode(loc_text or str(rec.get("text") or "")).lower()
    vns = set((rec.get("vars") or {}).keys()) if isinstance(rec.get("vars"), Mapping) else set()
    rarity = str(rec.get("rarity") or "")

    if "Damage" in vns or "Demise" in vns or "damage" in tl:
        vec[0] = 1.0
    if "Block" in vns or "BufferPower" in vns or "block" in tl:
        vec[1] = 1.0
    if "Heal" in vns or "HealPercent" in vns or "heal" in tl or "revive" in tl or "max hp" in tl:
        vec[2] = 1.0
    if "Energy" in vns or "energy" in tl or "star" in tl:
        vec[3] = 1.0
    if "Cards" in vns or "draw" in tl or "discard" in tl:
        vec[4] = 1.0
    if any(k.endswith("Power") and k not in ("WeakPower", "VulnerablePower", "PoisonPower", "DoomPower") for k in vns) or re.search(r"gain.*(?:strength|dexterity|focus|artifact|intangible|plating|aim|buffer)", tl):
        vec[5] = 1.0
    if any(k in vns for k in ("WeakPower", "VulnerablePower", "PoisonPower", "DoomPower", "Demise", "DamageDecrease")) or re.search(r"apply.*(?:weak|vulnerable|poison|doom)", tl):
        vec[6] = 1.0
    if re.search(r"choose.*add|create.*card|add.*into your hand|fill.*potion", tl):
        vec[7] = 1.0
    if "Repeat" in vns or re.search(r"played twice|costs?\s+0|return.*discard", tl):
        vec[8] = 1.0
    if "Forge" in vns or re.search(r"upgrade|forge|exhaust", tl):
        vec[9] = 1.0
    if re.search(r"\borb\b|channel|evoke|summon|osty", tl):
        vec[10] = 1.0
    if rarity == "Rare" or not vns or "Gold" in vns or "escape" in tl:
        vec[11] = 1.0
    return vec


# --------------------------------------------------------------------------- CleanGeneralMech Module


class CleanGeneralMech(nn.Module):
    """Unified, zero-patch general mechanism feature module matching Table 1.5b."""

    def __init__(self, layout: TokenLayout, catalog: Catalog | None, d_model: int, init_std: float = 0.02) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_card_rows = layout.regions["card"][1]
        self.n_relic_rows = layout.regions["relic"][1]
        self.n_potion_rows = layout.regions["potion"][1]
        self.n_power_rows = layout.regions["power"][1]
        self.n_event_opt_rows = layout.regions["event_option_key"][1]
        self.n_var_rows = layout.regions["var_name"][1]
        self._has_forecast = layout.forecast
        self._has_pub_v2 = layout.public_inputs_v2

        vocab = catalog.vocab if catalog is not None else None
        loc = load_localization_tables()

        c_tbl = np.zeros((self.n_card_rows, N_CLEAN_CARD_MECH), dtype=np.float32)
        r_tbl = np.zeros((self.n_relic_rows, N_RELIC_MECH), dtype=np.float32)
        r_thresh = np.zeros((self.n_relic_rows,), dtype=np.int32)
        pt_tbl = np.zeros((self.n_potion_rows, N_CLEAN_POTION_MECH), dtype=np.float32)
        pw_tbl = np.zeros((self.n_power_rows, N_POWER_MECH), dtype=np.float32)
        pw_mit = np.zeros((self.n_power_rows, N_POWER_MITIG), dtype=np.float32)
        ev_tbl = np.zeros((self.n_event_opt_rows, N_EVENT_MECH), dtype=np.float32)
        var_is_calc = np.zeros((self.n_var_rows,), dtype=np.float32)

        if catalog is not None and vocab is not None:
            card_loc = loc.get("cards", {})
            card_ents = vocab["card"].entries if "card" in vocab.categories else ()
            for idx, levels in catalog.entries.get("card", {}).items():
                if 0 <= idx < self.n_card_rows and isinstance(levels, list) and levels and isinstance(levels[0], Mapping):
                    nm = card_ents[idx] if idx < len(card_ents) else ""
                    txt = card_loc.get(f"{nm}.description") or ""
                    c_tbl[idx] = parse_clean_card_mech(levels[0], txt)
            relic_loc = loc.get("relics", {})
            relic_ents = vocab["relic"].entries if "relic" in vocab.categories else ()
            for idx, rec in catalog.entries.get("relic", {}).items():
                if 0 <= idx < self.n_relic_rows and isinstance(rec, Mapping):
                    nm = relic_ents[idx] if idx < len(relic_ents) else ""
                    txt = relic_loc.get(f"{nm}.description") or ""
                    v, th = parse_clean_relic_mech(rec, txt)
                    r_tbl[idx] = v
                    r_thresh[idx] = th
            pt_loc = loc.get("potions", {})
            pt_ents = vocab["potion"].entries if "potion" in vocab.categories else ()
            for idx, rec in catalog.entries.get("potion", {}).items():
                if 0 <= idx < self.n_potion_rows and isinstance(rec, Mapping):
                    nm = pt_ents[idx] if idx < len(pt_ents) else ""
                    txt = pt_loc.get(f"{nm}.smartDescription") or pt_loc.get(f"{nm}.description") or ""
                    pt_tbl[idx] = parse_clean_potion_mech(rec, txt)
            pw_loc = loc.get("powers", {})
            pw_cat = catalog.entries.get("power", {})
            for idx, nm in enumerate(vocab["power"].entries):
                if idx < 2 or idx >= self.n_power_rows:
                    continue
                txt = pw_loc.get(f"{nm}.smartDescription") or pw_loc.get(f"{nm}.description") or ""
                rec = pw_cat.get(idx) if isinstance(pw_cat, Mapping) else None
                pw_tbl[idx], pw_mit[idx] = parse_clean_power_mech(rec if isinstance(rec, Mapping) else None, txt)
            ev_loc = loc.get("events", {})
            anc_loc = loc.get("ancients", {})
            if "event_option_key" in vocab.categories:
                for idx, key in enumerate(vocab["event_option_key"].entries):
                    if idx < 2 or idx >= self.n_event_opt_rows:
                        continue
                    desc = (
                        ev_loc.get(f"{key}.description")
                        or ev_loc.get(key)
                        or anc_loc.get(f"{key}.description")
                        or anc_loc.get(key)
                        or ""
                    )
                    ev_tbl[idx] = parse_event_option_mech(key, desc)
            if "var_name" in vocab.categories:
                for idx, nm in enumerate(vocab["var_name"].entries):
                    if idx < self.n_var_rows and nm.startswith("Calculated"):
                        var_is_calc[idx] = 1.0

        self.register_buffer("card_mech", torch.from_numpy(c_tbl), persistent=False)
        self.register_buffer("relic_mech", torch.from_numpy(r_tbl), persistent=False)
        self.register_buffer("relic_thresh", torch.from_numpy(r_thresh), persistent=False)
        self.register_buffer("potion_mech", torch.from_numpy(pt_tbl), persistent=False)
        self.register_buffer("power_mech", torch.from_numpy(pw_tbl), persistent=False)
        self.register_buffer("power_mitig", torch.from_numpy(pw_mit), persistent=False)
        self.register_buffer("event_opt_mech", torch.from_numpy(ev_tbl), persistent=False)
        self.register_buffer("var_is_calc", torch.from_numpy(var_is_calc), persistent=False)

        orb_tbl, _ = build_orb_type_table(layout, catalog)
        self.register_buffer("orb_type_tbl", orb_tbl, persistent=False)

        n_mp = layout.regions["enum:MapPointType"][1] if "enum:MapPointType" in layout.regions else 16
        mp_tbl = torch.zeros((n_mp, 5), dtype=torch.float32)
        for col, name in enumerate(("Elite", "RestSite", "Shop", "Unknown", "Monster")):
            vid = _opt_id(vocab, "enum:MapPointType", name)
            if 0 <= vid < n_mp:
                mp_tbl[vid, col] = 1.0
        el_id = _opt_id(vocab, "enum:MapPointType", "Elite")
        if 0 <= el_id < n_mp:
            mp_tbl[el_id, 4] = 1.0
        self._n_mp_rows = n_mp
        self.register_buffer("mp_type_tbl", mp_tbl, persistent=False)

        # Protocol enums (not entity names!)
        self._id_arr_avail = _opt_id(vocab, "enum:ArrowStatus", "Retrieved")
        self._id_arr_away = _opt_id(vocab, "enum:ArrowStatus", "Away")
        self._id_arr_dest = _opt_id(vocab, "enum:ArrowStatus", "Destroyed")
        # Doom lethal power identified purely from localization text ("has {amount} or less hp") — zero hardcoded name!
        doom_mask = np.zeros((self.n_power_rows,), dtype=np.bool_)
        if vocab is not None and "power" in vocab.categories:
            pw_loc = loc.get("powers", {})
            for idx, nm in enumerate(vocab["power"].entries):
                if 2 <= idx < self.n_power_rows:
                    txt = strip_bbcode(pw_loc.get(f"{nm}.smartDescription") or pw_loc.get(f"{nm}.description") or "").lower()
                    if "has {amount} or less hp" in txt:
                        doom_mask[idx] = True
        self.register_buffer("power_is_doom_lethal", torch.from_numpy(doom_mask), persistent=False)

        # ALL column slots resolved strictly via `layout.slot(...)` — NEVER raw enum ints! (Fixes N-P0-1)
        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer("_seat_cols", torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_turn_cols",
            torch.tensor(self._mech_slots.turn_cols_tuple, dtype=torch.long) if self._mech_slots.has_turn else torch.empty(0, dtype=torch.long),
            persistent=False,
        )

        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_hflags = layout.slot(Ent.CARD, CardCol.HAND_FLAGS)
        self._r_rid = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_cnt = layout.slot(Ent.RELIC, RelicCol.COUNTER)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)
        self._pt_id = layout.slot(Ent.POTION, PotionCol.POTION_ID)
        self._pt_zone = layout.slot(Ent.POTION, PotionCol.ZONE)
        self._pt_flags = layout.slot(Ent.POTION, PotionCol.FLAGS)
        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)
        self._v_vid = layout.slot(Ent.VAR, VarCol.VAR_ID)
        self._v_shown = layout.slot(Ent.VAR, VarCol.SHOWN)
        self._v_base = layout.slot(Ent.VAR, VarCol.BASE)
        self._v_flags = layout.slot(Ent.VAR, VarCol.FLAGS)
        self._cr_poison = layout.slot(Ent.CREATURE, CreatureCol.POISON_NEXT_TURN)
        self._cr_maxhp = layout.slot(Ent.CREATURE, CreatureCol.MAX_HP)
        self._arr_seat = layout.slot(Ent.ARROW, ArrowCol.SEAT)
        self._arr_st = layout.slot(Ent.ARROW, ArrowCol.STATUS)
        self._mn_type = layout.slot(Ent.MAP_NODE, MapNodeCol.POINT_TYPE)
        self._mn_state = layout.slot(Ent.MAP_NODE, MapNodeCol.STATE)
        self._mn_flags = layout.slot(Ent.MAP_NODE, MapNodeCol.FLAGS)
        self._op_kind = layout.slot(Ent.OPTION, OptionCol.KIND)
        self._op_key = layout.slot(Ent.OPTION, "key")
        self._ev_opt_off = layout.regions["event_option_key"][0]
        self._op_price = layout.slot(Ent.OPTION, OptionCol.PRICE)
        self._op_flags = layout.slot(Ent.OPTION, OptionCol.FLAGS)
        if self._has_forecast:
            self._fc_dmg0 = layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT0)
            self._fc_hits = layout.slot(Ent.FORECAST, ForecastCol.HITS)
            self._fc_prob = layout.slot(Ent.FORECAST, ForecastCol.PROB)
            self._fc_ahead = layout.slot(Ent.FORECAST, ForecastCol.AHEAD)
        if self._has_pub_v2:
            self._pfoe_end_dmg = layout.slot(Ent.PUB_FOE_PASSIVE, PubFoePassiveCol.END_TURN_PASSIVE_DMG)
            self._pfoe_next_dmg = layout.slot(Ent.PUB_FOE_PASSIVE, PubFoePassiveCol.NEXT_TURN_START_DMG)
            self._pfoe_stuck = layout.slot(Ent.PUB_FOE_PASSIVE, PubFoePassiveCol.STUCK_ARROWS)
            self._prun_rem_price = layout.slot(Ent.PUB_RUN, PubRunCol.NEXT_REMOVAL_PRICE)

        # Learnable embeddings & projections
        self.pw_amt_emb = nn.Embedding(N_PW_AMT_BUCKETS, D_PW_AMT_EMB)
        self.var_val_emb = nn.Embedding(N_VAR_VAL_BUCKETS, D_VAR_VAL_EMB)
        self.arrow_emb = nn.Embedding(10, D_ARROW_EMB)
        self.melody_emb = nn.Embedding(8, D_MELODY_EMB)

        self.power_in = nn.Linear(POWER_IN_DIM, d_model, bias=False)
        self.var_in = nn.Linear(VAR_IN_DIM, d_model, bias=False)
        self.card_in = nn.Linear(CARD_IN_DIM, d_model, bias=False)
        self.relic_in = nn.Linear(RELIC_IN_DIM, d_model, bias=False)
        self.potion_in = nn.Linear(POTION_IN_DIM, d_model, bias=False)
        self.creature_in = nn.Linear(CREATURE_IN_DIM, d_model, bias=False)
        self.forecast_fix_in = nn.Linear(FORECAST_IN_DIM, d_model, bias=False)
        self.map_dp_in = nn.Linear(MAP_DP_DIM, d_model, bias=False)
        self.option_in = nn.Linear(OPTION_IN_DIM, d_model, bias=False)
        self.global_in = nn.Linear(GLOBAL_IN_DIM, d_model, bias=False)
        self.global_post = nn.Linear(GLOBAL_IN_DIM, d_model, bias=False)
        self._eval_fused_w_cache: dict[tuple[Any, ...], Tensor] = {}

        self._reset_deterministic(init_std)

    def train(self, mode: bool = True) -> "CleanGeneralMech":
        self._eval_fused_w_cache.clear()
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._eval_fused_w_cache.clear()
        super()._load_from_state_dict(*args, **kwargs)

    def project_entity_features(
        self,
        pw_in: Tensor,
        var_in_t: Tensor,
        card_feat: Tensor,
        relic_feat: Tensor,
        potion_feat: Tensor,
        cr_feat: Tensor,
        fc_feats: Tensor | None,
        map_dp_feat: Tensor | None,
        option_feat: Tensor | None,
        out_dtype: torch.dtype,
    ) -> Tensor:
        """Fuse all active bias-free entity projections into one GEMM (0.0 semantic drift)."""
        feats: list[Tensor] = [
            pw_in,
            var_in_t,
            card_feat.to(out_dtype),
            relic_feat.to(out_dtype),
            potion_feat.to(out_dtype),
            cr_feat.to(out_dtype),
        ]
        weights: list[Tensor] = [
            self.power_in.weight,
            self.var_in.weight,
            self.card_in.weight,
            self.relic_in.weight,
            self.potion_in.weight,
            self.creature_in.weight,
        ]
        mask_bits = 0
        if fc_feats is not None:
            feats.append(fc_feats.to(out_dtype))
            weights.append(self.forecast_fix_in.weight)
            mask_bits |= 1
        if map_dp_feat is not None:
            feats.append(map_dp_feat.to(out_dtype))
            weights.append(self.map_dp_in.weight)
            mask_bits |= 2
        if option_feat is not None:
            feats.append(option_feat.to(out_dtype))
            weights.append(self.option_in.weight)
            mask_bits |= 4

        x_cat = torch.cat(feats, dim=1)
        if (not self.training) and (not torch.is_grad_enabled()):
            w0 = weights[0]
            key = (
                mask_bits,
                w0.device,
                out_dtype,
                tuple(-1 if w.is_inference() else int(w._version) for w in weights),
            )
            w_cat = self._eval_fused_w_cache.get(key)
            if w_cat is None:
                if len(self._eval_fused_w_cache) >= 16:
                    self._eval_fused_w_cache.clear()
                w_cat = torch.cat([w.to(out_dtype) for w in weights], dim=1)
                self._eval_fused_w_cache[key] = w_cat
            return torch.nn.functional.linear(x_cat, w_cat)
        w_cat = torch.cat(weights, dim=1)
        return torch.nn.functional.linear(x_cat, w_cat.to(out_dtype))

    def _reset_deterministic(self, init_std: float) -> None:
        g = torch.Generator().manual_seed(CLEAN_MECH_INIT_SEED)
        with torch.no_grad():
            for emb in (self.pw_amt_emb, self.var_val_emb, self.arrow_emb, self.melody_emb):
                emb.weight.copy_(torch.empty_like(emb.weight).normal_(0.0, 0.2, generator=g))
            for lin in (
                self.power_in, self.var_in, self.card_in, self.relic_in, self.potion_in,
                self.creature_in, self.forecast_fix_in, self.map_dp_in, self.option_in,
                self.global_in, self.global_post,
            ):
                lin.weight.copy_(torch.empty_like(lin.weight).normal_(0.0, init_std, generator=g))

    def _compute_raw_features(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        edges: Tensor,
        dest: Tensor,
        B: int,
        T: int,
    ) -> dict[str, Tensor]:
        """Pure no-grad feature computation (shared by `forward` and teacher-parity audit tests)."""
        shared = build_mech_shared(
            self._mech_slots,
            self._seat_cols,
            self._turn_cols if self._mech_slots.has_turn else None,
            self.orb_type_tbl,
            types,
            raw,
            rel,
            dest,
            B,
            T,
            need_relic=True,
            need_class=True,
            need_tactical=True,
        )
        dev = shared.dev
        BT = shared.BT
        M = shared.M
        sink_b = shared.sink_b
        sink_bt = shared.sink_bt
        sink_b_rows = shared.sink_b_rows
        sink_bt_rows = shared.sink_bt_rows
        tok_ok = shared.tok_ok
        b_tok = shared.b_tok
        rel0_b = shared.rel0_b

        sb = shared.seat_b
        seat_hp = sb[:, S_HP].clamp_min(0.0)
        seat_block = sb[:, S_BLOCK].clamp_min(0.0)
        seat_gold = sb[:, S_GOLD].clamp_min(0.0)
        orb_cap = sb[:, S_ORB_CAP].clamp_min(0.0)
        pot_slots = sb[:, S_POT_SLOTS].clamp_min(0.0)
        stars = sb[:, S_STARS].clamp_min(0.0)
        stars_g = sb[:, S_STARS_G].clamp_min(0.0)
        arr_avail_s = sb[:, S_ARR_AVAIL].clamp_min(0.0)
        mel_bits = sb[:, S_MELODY].to(torch.int32).clamp(0, 7)

        is_glob = (types == int(Ent.GLOBAL)) & tok_ok
        kind_b = torch.zeros(B + sink_b, device=dev, dtype=torch.int32).index_add(
            0, torch.where(is_glob, b_tok, sink_b_rows), raw[:, self._g_kind].to(torch.int32)
        )[:B]
        is_shop_b = (kind_b == int(Kind.SHOP)).float()
        rem_price_b = torch.full((B,), 75.0, device=dev, dtype=torch.float32)
        if self._has_pub_v2:
            is_prun = (types == int(Ent.PUB_RUN)) & shared.rel0_tok_ok
            pr_p = raw[:, self._prun_rem_price].float().clamp_min(0.0)
            has_pr = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_prun, rel0_b, sink_b_rows), torch.ones_like(pr_p)
            )[:B] > 0.5
            pr_sum = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_prun, rel0_b, sink_b_rows), pr_p
            )[:B]
            rem_price_b = torch.where(has_pr & (pr_sum > 0.0), pr_sum, rem_price_b)

        # ---- 1. PowerMech (amount discrete buckets + auto-parsed 20d tags) ----
        is_pow = shared.is_pow
        assert is_pow is not None and shared.pw_on_p is not None and shared.pw_on_e is not None
        pw_pid = torch.where(is_pow, raw[:, self._pw_pid].long(), 0).clamp(0, self.n_power_rows - 1)
        pw_amt = torch.where(is_pow, raw[:, self._pw_amt].to(torch.int32), 0)
        pw_bkt = torch.where(pw_amt < -4, 0, torch.where(pw_amt > 16, 22, (pw_amt + 5).clamp(1, 21)))
        pw_bkt = torch.where(is_pow, pw_bkt, 5).long()
        is_pow_f = is_pow.float().unsqueeze(-1)
        pw_m = self.power_mech[pw_pid] * is_pow_f
        pw_flags = torch.stack(
            [pw_amt == 0, pw_amt == 1, pw_amt == 2, pw_amt < 0, shared.pw_on_p, shared.pw_on_e], dim=1
        ).float() * is_pow_f

        # ---- 2. VarMech (discrete small-int buckets + Calculated* prefix) ----
        is_var = types == int(Ent.VAR)
        v_vid = torch.where(is_var, raw[:, self._v_vid].long(), 0).clamp(0, self.n_var_rows - 1)
        v_sh = torch.where(is_var, raw[:, self._v_shown].to(torch.int32), 0)
        v_bs = torch.where(is_var, raw[:, self._v_base].to(torch.int32), 0)
        v_fl = torch.where(is_var, raw[:, self._v_flags].to(torch.int32), 0)
        v_bkt = torch.where(v_sh < 0, 18, torch.where(v_sh > 16, 17, v_sh.clamp(0, 16)))
        v_bkt = torch.where(is_var, v_bkt, 0).long()
        is_var_f = is_var.float().unsqueeze(-1)
        v_flags = torch.stack(
            [
                self.var_is_calc[v_vid],
                ((v_fl & 1) != 0).float(),
                ((v_fl & 4) != 0).float(),
                (v_sh > v_bs).float(),
                (v_sh < v_bs).float(),
                (v_sh != 0).float(),
            ],
            dim=1,
        ) * is_var_f

        # ---- 3. CardMech + Generalized All-6-Class Deck Set-Density ----
        assert shared.is_card is not None and shared.c_in_hand is not None
        is_card = shared.is_card
        c_id = torch.where(is_card, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
        c_zone = raw[:, self._c_zone]
        c_seat = raw[:, self._c_seat]
        c_cnt = raw[:, self._c_cnt].float().clamp_min(1.0)
        c_hfl = raw[:, self._c_hflags]
        c_can_play = shared.c_in_hand & ((c_hfl & int(HandFlag.CAN_PLAY)) != 0)
        c_static = self.card_mech[c_id] * is_card.float().unsqueeze(-1)
        c_live = torch.stack(
            [
                shared.c_in_hand.float(),
                c_can_play.float(),
                (c_zone == int(Zone.DECK)).float(),
                (c_zone == int(Zone.OFFER)).float(),
            ],
            dim=1,
        ) * is_card.float().unsqueeze(-1)
        card_feat = torch.cat([c_static, c_live], dim=1)

        own_card = is_card & (c_seat == shared.act_seat_of_tok)
        in_deck_z = own_card & (c_zone == int(Zone.DECK))
        in_cmb_z = own_card & (c_zone >= int(Zone.HAND)) & (c_zone <= int(Zone.PLAY))
        has_cmb_cards = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(in_cmb_z, b_tok, sink_b_rows), torch.ones(M, device=dev)
        )[:B] > 0.5
        use_for_dens = torch.where(has_cmb_cards[b_tok], in_cmb_z, in_deck_z)
        dens_w = torch.where(use_for_dens, c_cnt, 0.0).unsqueeze(-1) * c_static
        deck_dens_b = _symlog(
            torch.zeros((B + sink_b, N_CLEAN_CARD_MECH), device=dev, dtype=torch.float32)
            .index_add(0, torch.where(use_for_dens, b_tok, sink_b_rows), dens_w)[:B]
        )

        n_shoot_playable = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(c_can_play, b_tok, sink_b_rows), c_static[:, CC_FOOL_SHOOT]
        )[:B]

        # ---- 4. RelicMech (auto-parsed 32d tags + counter boundary proximity) ----
        is_rel = shared.is_relic
        r_id = torch.where(is_rel, raw[:, self._r_rid].long(), 0).clamp(0, self.n_relic_rows - 1)
        r_cnt = raw[:, self._r_cnt].float()
        r_fl = raw[:, self._r_flags]
        r_th = self.relic_thresh[r_id].float()
        r_has_th = r_th > 0.0
        r_rem = torch.where(r_has_th & (r_cnt >= 0.0), (r_th - r_cnt).clamp(-5.0, 20.0), 0.0)
        r_live = torch.stack(
            [
                (r_cnt >= 0.0).float(),
                _symlog(r_cnt.clamp_min(0.0)),
                (r_cnt == 0.0).float(),
                (r_cnt == 1.0).float(),
                (r_has_th & (r_rem == 1.0)).float(),
                (r_has_th & (r_rem == 0.0)).float(),
                torch.where(r_has_th, (r_cnt / r_th.clamp_min(1.0)).clamp(0.0, 2.0), 0.0),
                ((r_fl & int(RelicFlag.TRIGGER_ARMED)) != 0).float(),
                ((r_fl & int(RelicFlag.USED_UP)) != 0).float(),
                ((r_fl & int(RelicFlag.WAX)) != 0).float(),
                ((r_fl & int(RelicFlag.MELTED)) != 0).float(),
                shared.is_rel_own.float(),
            ],
            dim=1,
        ) * is_rel.float().unsqueeze(-1)
        relic_feat = torch.cat([self.relic_mech[r_id] * is_rel.float().unsqueeze(-1), r_live], dim=1)

        # ---- 5. PotionMech ----
        assert shared.is_pot is not None and shared.p_owned is not None and shared.p_usable is not None
        is_pot = shared.is_pot
        pt_id = torch.where(is_pot, raw[:, self._pt_id].long(), 0).clamp(0, self.n_potion_rows - 1)
        pt_fl = raw[:, self._pt_flags]
        pt_live = torch.stack(
            [
                shared.p_owned.float(),
                shared.p_usable.float(),
                ((pt_fl & int(PotionFlag.DISCARDABLE)) != 0).float(),
                (is_pot & (raw[:, self._pt_zone] == int(ItemZone.OFFER))).float(),
            ],
            dim=1,
        ) * is_pot.float().unsqueeze(-1)
        potion_feat = torch.cat([self.potion_mech[pt_id] * is_pot.float().unsqueeze(-1), pt_live], dim=1)

        n_pot_owned = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(shared.p_owned, b_tok, sink_b_rows), torch.ones(M, device=dev)
        )[:B]
        n_pot_usable = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(shared.p_usable, b_tok, sink_b_rows), torch.ones(M, device=dev)
        )[:B]
        has_pot_offer = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_pot & (raw[:, self._pt_zone] == int(ItemZone.OFFER)), b_tok, sink_b_rows), torch.ones(M, device=dev)
        )[:B] > 0.5

        # ---- 6. Creatures, Generic Pets, Doom & PUB_FOE_PASSIVE (exact `layout.slot`!) ----
        assert shared.is_cr is not None and shared.cr_kind is not None and shared.cr_seat is not None
        assert shared.cr_alive is not None and shared.cr_hit is not None and shared.cr_hp is not None and shared.cr_block is not None
        assert shared.is_enemy_alive is not None
        is_cr = shared.is_cr
        cr_hp = shared.cr_hp
        cr_blk = shared.cr_block
        cr_maxhp = raw[:, self._cr_maxhp].float().clamp_min(1.0)
        cr_poison = raw[:, self._cr_poison].float().clamp_min(0.0)
        is_pet_alive = is_cr & (shared.cr_kind == int(CreatureKind.PET)) & (shared.cr_seat == shared.act_seat_of_tok) & shared.cr_alive

        doom_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
        is_doom_pw = is_pow & self.power_is_doom_lethal[pw_pid] & shared.rel0_tok_ok
        doom_tok.index_add_(0, torch.where(is_doom_pw, shared.rel0_tok, sink_bt_rows), pw_amt.float().clamp_min(0.0))
        doom_per_row = doom_tok.index_select(0, shared.tok_idx_read)

        stuck_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
        end_pass_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
        next_pass_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
        if self._has_pub_v2:
            is_pfoe = (types == int(Ent.PUB_FOE_PASSIVE)) & shared.rel0_tok_ok
            stuck_tok.index_add_(0, torch.where(is_pfoe, shared.rel0_tok, sink_bt_rows), raw[:, self._pfoe_stuck].float().clamp_min(0.0))
            end_pass_tok.index_add_(0, torch.where(is_pfoe, shared.rel0_tok, sink_bt_rows), raw[:, self._pfoe_end_dmg].float().clamp_min(0.0))
            next_pass_tok.index_add_(0, torch.where(is_pfoe, shared.rel0_tok, sink_bt_rows), raw[:, self._pfoe_next_dmg].float().clamp_min(0.0))
        stuck_per_row = stuck_tok.index_select(0, shared.tok_idx_read)
        end_pass_per_row = end_pass_tok.index_select(0, shared.tok_idx_read)
        next_pass_per_row = next_pass_tok.index_select(0, shared.tok_idx_read)

        is_en = shared.is_enemy_alive
        doom_lethal = is_en & (doom_per_row > 0.0) & (doom_per_row >= cr_hp)
        poison_lethal = is_en & (cr_poison > 0.0) & (cr_poison >= cr_hp)
        end_pass_lethal = is_en & (end_pass_per_row > 0.0) & (end_pass_per_row >= (cr_hp + cr_blk))
        next_pass_lethal = is_en & (next_pass_per_row > 0.0) & (next_pass_per_row >= cr_hp)
        cr_feat = torch.stack(
            [
                is_pet_alive.float(),
                _symlog(torch.where(is_pet_alive, cr_hp, 0.0)),
                torch.where(is_en & (cr_hp > 0.0), (doom_per_row / cr_hp.clamp_min(1.0)).clamp(0.0, 2.0), 0.0),
                doom_lethal.float(),
                poison_lethal.float(),
                end_pass_lethal.float(),
                next_pass_lethal.float(),
                (stuck_per_row / 6.0).clamp(0.0, 2.0),
                (cr_hp / cr_maxhp).clamp(0.0, 1.0),
            ],
            dim=1,
        ) * is_cr.float().unsqueeze(-1)  # (M, 9)

        pet_hp_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_pet_alive, b_tok, sink_b_rows), cr_hp.clamp_min(0.0)
        )[:B]
        n_doom_lethal_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(doom_lethal, b_tok, sink_b_rows), torch.ones(M, device=dev)
        )[:B]
        tot_stuck_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_en, b_tok, sink_b_rows), stuck_per_row
        )[:B]

        # ---- 7. Orbs (all 19 named cols of `shared.orb_b` + exact `_dark_orb_fix`) ----
        assert shared.orb_b is not None and shared.orb_b.shape[1] == ORB_B_COLS
        ob = shared.orb_b
        n_orbs = ob[:, ORB_N]
        frost_pas = ob[:, ORB_FROST_PAS]
        light_pas = ob[:, ORB_LIGHT_PAS]
        dark_evo_tot = ob[:, ORB_DARK_EVO_TOT]
        glass_pas = ob[:, ORB_GLASS_PAS]
        front_is_frost = ob[:, ORB_FRONT_FROST].clamp(0.0, 1.0)
        front_is_light = ob[:, ORB_FRONT_LIGHT].clamp(0.0, 1.0)
        front_is_dark = ob[:, ORB_FRONT_DARK].clamp(0.0, 1.0)
        front_is_plas = ob[:, ORB_FRONT_PLAS].clamp(0.0, 1.0)
        front_is_glass = ob[:, ORB_FRONT_GLASS].clamp(0.0, 1.0)
        front_evo = ob[:, ORB_FRONT_EVO]
        front_dark_evo = ob[:, ORB_FRONT_DARK_EVO]
        front_frost_evo = ob[:, ORB_FRONT_FROST_EVO]
        last_orb_evo = ob[:, ORB_LAST_EVO]
        unique_orb_types = (ob[:, ORB_N_FROST : ORB_N_GLASS + 1] > 0.5).float().sum(dim=1)
        orbs_full = (orb_cap > 0.5) & (n_orbs >= orb_cap)
        overflow_evo_blk = torch.where(orbs_full, front_frost_evo, 0.0)
        overflow_evo_eng = (orbs_full & (front_is_plas > 0.5)).float()

        # Exact DarkOrb.Evoke() target selection (`HittableEnemies.MinBy(c => c.CurrentHp)`: first in stable Table.CREATURES order)
        # + text-parsed damage-negation / HP-cap mitigation (identical to teacher `TacticalMech._dark_orb_fix`, zero hardcoded names!)
        is_hit_en = is_en & shared.cr_hit & (cr_hp > 0.0)
        min_ehp = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
            0, torch.where(is_hit_en, b_tok, sink_b_rows), cr_hp, reduce="amin", include_self=True
        )[:B]
        has_enemy_b = min_ehp < 1e8
        is_weak = is_hit_en & (cr_hp <= min_ehp[b_tok] + 0.5)
        first_weak_dest = torch.full((B + sink_b,), BT + 1, device=dev, dtype=torch.int32).scatter_reduce(
            0, torch.where(is_weak, b_tok, sink_b_rows), dest.to(torch.int32), reduce="amin", include_self=True
        )[:B].long()
        is_dark_tgt = is_weak & (dest == first_weak_dest[b_tok])
        dark_tgt_hp = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_dark_tgt, b_tok, sink_b_rows), cr_hp
        )[:B]
        dark_tgt_blk = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_dark_tgt, b_tok, sink_b_rows), cr_blk
        )[:B]

        on_dark_tgt = is_pow & (shared.rel0_tok == first_weak_dest[rel0_b])
        on_dark_tgt_pos = on_dark_tgt & (pw_amt > 0)
        pw_mit_row = self.power_mitig[pw_pid]
        dark_tgt_flags = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
            0,
            torch.where(on_dark_tgt_pos, rel0_b, sink_b_rows),
            pw_mit_row[:, :3],
        )[:B]
        dark_tgt_intang = dark_tgt_flags[:, PMIT_INTANGIBLE] > 0.5
        dark_tgt_buffer = dark_tgt_flags[:, PMIT_BUFFER] > 0.5
        dark_tgt_slippery = dark_tgt_flags[:, PMIT_SLIPPERY] > 0.5
        is_amt_cap_pw = (
            (on_dark_tgt_pos & (pw_mit_row[:, PMIT_HARD_TO_KILL] > 0.5))
            | (on_dark_tgt & (pw_amt >= 0) & (pw_mit_row[:, PMIT_HARDENED_SHELL] > 0.5))
        )
        dark_tgt_hp_cap = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
            0,
            torch.where(is_amt_cap_pw, rel0_b, sink_b_rows),
            pw_amt.float().clamp_min(0.0),
            reduce="amin",
            include_self=True,
        )[:B]
        dark_dmg = torch.where(dark_tgt_intang, front_dark_evo.clamp_max(1.0), front_dark_evo)
        dark_unblocked = (dark_dmg - dark_tgt_blk).clamp_min(0.0)
        dark_hp_lost = torch.minimum(dark_unblocked, dark_tgt_hp_cap)
        dark_hp_lost = torch.where(dark_tgt_slippery, dark_hp_lost.clamp_max(1.0), dark_hp_lost)
        dark_hp_lost = torch.where(dark_tgt_buffer, dark_hp_lost.new_zeros(()), dark_hp_lost)
        dark_can_kill = (has_enemy_b & (front_dark_evo > 0.0) & (dark_hp_lost >= dark_tgt_hp)).float()

        inc_b = shared.turn_b[:, 0].clamp_min(0.0) if shared.turn_b is not None else torch.zeros(B, device=dev)
        hp_loss_after_frost = (inc_b - seat_block - frost_pas).clamp_min(0.0)
        frost_saves_lethal = ((inc_b > seat_block + seat_hp) & (hp_loss_after_frost < seat_hp) & (frost_pas > 0.0)).float()
        hp_loss_after_pet = (inc_b - seat_block - pet_hp_b).clamp_min(0.0)
        pet_saves_lethal = ((inc_b > seat_block + seat_hp) & (hp_loss_after_pet < seat_hp) & (pet_hp_b > 0.0)).float()

        # Arrows from Table.ARROWS
        is_arr = (types == int(Ent.ARROW)) & tok_ok & (raw[:, self._arr_seat] == shared.act_seat_of_tok)
        arr_st = raw[:, self._arr_st]
        arr_cnts = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
            0,
            torch.where(is_arr, b_tok, sink_b_rows),
            torch.stack(
                [
                    (arr_st == self._id_arr_avail).float(),
                    (arr_st == self._id_arr_away).float(),
                    (arr_st == self._id_arr_dest).float(),
                ],
                dim=1,
            ),
        )[:B]
        arr_avail = torch.maximum(arr_avail_s, arr_cnts[:, 0])
        arr_away = arr_cnts[:, 1]
        arr_dest = arr_cnts[:, 2]
        arr_tot = (arr_avail + arr_away + arr_dest).clamp_min(0.0)
        arr_bkt = arr_avail.to(torch.long).clamp(0, 9)
        shoot_gt_arr = ((n_shoot_playable > 0.5) & (n_shoot_playable > arr_avail)).float()
        mel_wah = ((mel_bits & 1) != 0).float()
        mel_cho = ((mel_bits & 2) != 0).float()
        mel_ki = ((mel_bits & 4) != 0).float()
        mel_cnt = (mel_wah + mel_cho + mel_ki) / 3.0

        # ---- 8. Forecast Multi-Hit Fix ----
        if self._has_forecast:
            is_fc = (types == int(Ent.FORECAST)) & shared.rel0_tok_ok
            fc_dmg_i16 = raw[:, self._fc_dmg0]
            fc_hits_i16 = raw[:, self._fc_hits]
            fc_dmg = fc_dmg_i16.float().clamp_min(0.0)
            fc_hits = fc_hits_i16.float().clamp_min(1.0)
            fc_prob = raw[:, self._fc_prob].float().clamp(0.0, 10000.0) * 1e-4
            fc_ah = raw[:, self._fc_ahead]
            fc_is_atk = is_fc & (fc_dmg_i16 >= 0)
            fc_tot = torch.where(fc_is_atk, fc_dmg * fc_hits, 0.0)
            fc_exp = fc_tot * fc_prob
            fc_t1 = fc_is_atk & (fc_ah == 1)
            fc_t2 = fc_is_atk & (fc_ah == 2)
            fc_multi = fc_is_atk & (fc_hits_i16 > 1)
            fc_feats = torch.stack(
                [
                    _symlog(fc_exp), _symlog(fc_tot), fc_prob, fc_multi.float(),
                    (fc_ah == 1).float(), (fc_ah == 2).float(),
                    (fc_exp >= 15.0).float(), (fc_tot >= 25.0).float(),
                ],
                dim=1,
            ) * is_fc.float().unsqueeze(-1)
            fc_b_buf = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
                0,
                torch.where(is_fc, rel0_b, sink_b_rows),
                torch.stack([torch.where(fc_t1, fc_exp, 0.0), torch.where(fc_t2, fc_exp, 0.0), (fc_t1 & fc_multi).float()], dim=1),
            )[:B]
            max_t1 = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(fc_t1, rel0_b, sink_b_rows), fc_tot, reduce="amax", include_self=True
            )[:B]
            exp_t1, exp_t2 = fc_b_buf[:, 0], fc_b_buf[:, 1]
            fc_g = torch.stack(
                [
                    _symlog(exp_t1), _symlog(max_t1), _symlog(exp_t2),
                    ((seat_hp > 0.0) & (exp_t1 >= seat_hp)).float(),
                    ((seat_hp > 0.0) & (exp_t1 >= 0.5 * seat_hp)).float(),
                    fc_b_buf[:, 2].clamp(0.0, 4.0) * 0.25,
                ],
                dim=1,
            )
        else:
            fc_feats = torch.zeros((M, FORECAST_IN_DIM), device=dev, dtype=torch.float32)
            fc_g = torch.zeros((B, 6), device=dev, dtype=torch.float32)

        # ---- 9. Exact 16-Step GPU/CPU Map DAG Path DP ----
        dp_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        is_mn = (types == int(Ent.MAP_NODE)) & tok_ok
        mn_pt = torch.where(is_mn, raw[:, self._mn_type].long(), 0).clamp(0, self._n_mp_rows - 1)
        mn_st = raw[:, self._mn_state]
        mn_fl = raw[:, self._mn_flags]
        mn_types = self.mp_type_tbl[mn_pt]
        mn_is_qu = ((mn_fl & int(MapNodeFlag.QUEST)) != 0).to(dp_dtype).unsqueeze(1)
        mn_is_rc = (mn_st == int(MapNodeState.REACHABLE)).to(dp_dtype).unsqueeze(1)
        mn_is_cu_b = mn_st == int(MapNodeState.CURRENT)
        mn_is_cu = mn_is_cu_b.to(dp_dtype).unsqueeze(1)

        mn_pack = torch.cat(
            [torch.ones((M, 1), device=dev, dtype=dp_dtype), mn_types[:, 0:4].to(dp_dtype), mn_is_qu, mn_types[:, 4:5].to(dp_dtype), mn_is_rc, mn_is_cu],
            dim=1,
        )
        mn_idx = torch.where(is_mn, dest, sink_bt_rows)
        t_pack = torch.zeros((BT + 1 + sink_bt, 9), device=dev, dtype=dp_dtype)
        t_pack.scatter_(0, mn_idx.unsqueeze(1).expand(-1, 9), mn_pack)
        t_pack = t_pack[: BT + 1]

        t_is_mn_f = t_pack[:BT, 0]
        t_is_mn = t_is_mn_f > 0.5
        t_max_base = t_pack[:BT, 1:7]
        t_elite, t_rest, t_shop, t_quest = t_pack[:BT, 1], t_pack[:BT, 2], t_pack[:BT, 3], t_pack[:BT, 5]
        t_curr = t_pack[:, 8] > 0.5

        Ne = edges.shape[0]
        sink_e = 2048 if dev.type == "cuda" else 1
        erow = torch.arange(Ne, device=dev)
        sink_e_rows = (BT + 1) + (erow & (sink_e - 1))
        e0, e1 = edges[:, 0], edges[:, 1]
        out_e = (edges[:, 2] == 0) & (e0 < BT) & (e1 < BT)
        e0_c, e1_c = e0.clamp(0, BT - 1), e1.clamp(0, BT - 1)
        eu = torch.where(out_e, e0_c, sink_e_rows)
        ev = torch.where(out_e, e1_c, BT)

        has_curr_any = torch.zeros(B + sink_b, device=dev, dtype=torch.bool).scatter_(
            0, torch.where(is_mn & mn_is_cu_b, b_tok, sink_b_rows), True
        )[:B]
        has_out_edge = torch.zeros(BT + 1 + sink_e, device=dev, dtype=torch.bool).scatter_(0, eu, True)[:BT]
        is_dir_curr = out_e & t_curr[torch.where(out_e, e0_c, BT)]
        direct_from_curr = torch.zeros(BT + 1 + sink_e, device=dev, dtype=torch.bool).scatter_(
            0, torch.where(is_dir_curr, e1_c, sink_e_rows), True
        )[: BT + 1]

        BIG = 32.0
        t_dist_tgt = torch.stack([t_elite, t_rest, t_shop, t_quest], dim=1) > 0.5
        t_elite_b = t_elite > 0.5
        dp = torch.zeros((BT + 1 + sink_e, 12), device=dev, dtype=dp_dtype)
        dp[:BT, 0:6] = t_max_base
        dp[:BT, 6] = t_rest
        dp[:BT, 7] = torch.where(t_is_mn, BIG - t_elite, 0.0).to(dp_dtype)
        dp[:BT, 8:12] = torch.where(t_dist_tgt, BIG, 0.0).to(dp_dtype)

        mult = torch.empty((BT, 12), device=dev, dtype=dp_dtype)
        bias = torch.empty((BT, 12), device=dev, dtype=dp_dtype)
        lo = torch.zeros((BT, 12), device=dev, dtype=dp_dtype)
        hi = torch.full((BT, 12), BIG, device=dev, dtype=dp_dtype)
        mult[:, 0:6] = t_is_mn_f.unsqueeze(1)
        bias[:, 0:6] = t_max_base
        mult[:, 6] = (~t_elite_b).to(dp_dtype)
        bias[:, 6] = t_rest
        hi[:, 6] = 1.0
        mult[:, 7] = (t_is_mn & has_out_edge).to(dp_dtype)
        bias[:, 7] = torch.where(t_is_mn, torch.where(has_out_edge, -t_elite, BIG - t_elite), 0.0).to(dp_dtype)
        lo[:, 7] = -BIG
        mult[:, 8:12] = 1.0
        bias[:, 8:12] = -1.0
        lo[:, 8:12] = torch.where(t_dist_tgt, BIG, 0.0).to(dp_dtype)

        eu12 = eu.unsqueeze(1).expand(-1, 12)
        c_all = torch.zeros_like(dp)
        for _ in range(MAP_DP_STEPS):
            c_all[:BT].zero_()
            c_all.scatter_reduce_(0, eu12, dp.index_select(0, ev), reduce="amax", include_self=True)
            torch.addcmul(bias, c_all[:BT], mult, out=c_all[:BT])
            c_all[:BT].clamp_(lo, hi)
            dp, c_all = c_all, dp

        dp_ti = dp.index_select(0, shared.tok_idx_read).float()
        dp_max_el_ti = dp_ti[:, 0]
        dp_max_re_ti = dp_ti[:, 1]
        dp_max_sh_ti = dp_ti[:, 2]
        dp_max_un_ti = dp_ti[:, 3]
        dp_max_qu_ti = dp_ti[:, 4]
        dp_max_fi_ti = dp_ti[:, 5]
        dp_re_b4_ti = dp_ti[:, 6]
        t_is_mn_full = t_pack[:, 0] > 0.5
        dp_min_el_ti = torch.where(t_is_mn_full[shared.tok_idx_read], BIG - dp_ti[:, 7], 0.0)
        d_el_r = BIG - dp_ti[:, 8]
        d_re_r = BIG - dp_ti[:, 9]
        d_sh_r = BIG - dp_ti[:, 10]
        d_qu_r = BIG - dp_ti[:, 11]
        d_el_ok = d_el_r < BIG - 0.5
        d_re_ok = d_re_r < BIG - 0.5
        d_sh_ok = d_sh_r < BIG - 0.5
        d_qu_ok = d_qu_r < BIG - 0.5
        is_reach_row = is_mn & (mn_st == int(MapNodeState.REACHABLE))
        needs_flight = (is_reach_row & has_curr_any[b_tok] & (~direct_from_curr.index_select(0, shared.tok_idx_read))).float()
        map_dp_feat = torch.stack(
            [
                (dp_max_el_ti * 0.25).clamp(0.0, 2.0),
                (dp_min_el_ti * 0.25).clamp(0.0, 2.0),
                (dp_max_re_ti * 0.25).clamp(0.0, 2.0),
                (dp_max_sh_ti * 0.25).clamp(0.0, 2.0),
                (dp_max_un_ti * 0.15).clamp(0.0, 2.0),
                (dp_max_qu_ti * 0.5).clamp(0.0, 2.0),
                (dp_max_fi_ti * 0.1).clamp(0.0, 2.0),
                torch.where(d_el_ok, d_el_r * 0.1, 0.0),
                d_el_ok.float(),
                torch.where(d_re_ok, d_re_r * 0.1, 0.0),
                d_re_ok.float(),
                torch.where(d_sh_ok, d_sh_r * 0.1, 0.0),
                torch.where(d_qu_ok, d_qu_r * 0.1, 0.0),
                d_qu_ok.float(),
                dp_re_b4_ti,
                needs_flight,
            ],
            dim=1,
        ) * is_mn.float().unsqueeze(-1)

        # ---- 10. Shop Budget + EventOption Auto-Parsed Tags ----
        is_opt = (types == int(Ent.OPTION)) & tok_ok
        op_kind = raw[:, self._op_kind]
        is_ev_opt = is_opt & (op_kind == int(OptionKind.EVENT_OPTION))
        is_sh_opt = is_opt & (op_kind == int(OptionKind.SHOP_ENTRY))
        op_key = torch.where(is_ev_opt, raw[:, self._op_key].long() - self._ev_opt_off, 0).clamp(0, self.n_event_opt_rows - 1)
        ev_m = self.event_opt_mech[op_key] * is_ev_opt.float().unsqueeze(-1)

        op_price = raw[:, self._op_price].float().clamp_min(0.0)
        op_fl = raw[:, self._op_flags]
        gold_row = seat_gold[b_tok]
        rem_p_row = rem_price_b[b_tok]
        sh_budget = torch.stack(
            [
                _symlog((gold_row - op_price).clamp_min(0.0)),
                (op_price / gold_row.clamp_min(1.0)).clamp(0.0, 2.0),
                (gold_row >= op_price + rem_p_row).float(),
                ((op_fl & int(OptionFlag.AFFORDABLE)) != 0).float(),
                ((op_fl & int(OptionFlag.ON_SALE)) != 0).float(),
                ((op_fl & int(OptionFlag.LETHAL)) != 0).float(),
            ],
            dim=1,
        ) * torch.where(is_sh_opt | is_ev_opt, 1.0, 0.0).unsqueeze(-1)
        option_feat = torch.cat([ev_m, sh_budget], dim=1)

        # ---- 11. Global 52-dim Table-Computed Resources & Lethals ----
        glob_res = torch.cat(
            [
                torch.stack(
                    [
                        # Orbs (22 dims — full 19-col `shared.orb_b` coverage + exact `_dark_orb_fix`!)
                        orb_cap * 0.1, n_orbs * 0.1, (orb_cap - n_orbs).clamp_min(0.0) * 0.1, orbs_full.float(),
                        _symlog(frost_pas), _symlog(light_pas), _symlog(dark_evo_tot), _symlog(glass_pas),
                        _symlog(front_evo), _symlog(front_dark_evo), _symlog(front_frost_evo), _symlog(last_orb_evo),
                        _symlog(overflow_evo_blk), overflow_evo_eng,
                        _symlog(hp_loss_after_frost), frost_saves_lethal, dark_can_kill,
                        unique_orb_types * 0.2,
                        front_is_frost, front_is_light, front_is_dark, front_is_plas + front_is_glass,
                        # Pets & Doom (6 dims)
                        (pet_hp_b > 0.0).float(), _symlog(pet_hp_b), _symlog(hp_loss_after_pet),
                        pet_saves_lethal, (n_doom_lethal_b > 0.5).float(), n_doom_lethal_b.clamp(0.0, 5.0) * 0.2,
                        # Fool Arrows & Melody (10 dims)
                        arr_tot * 0.125, arr_avail * 0.125, arr_away * 0.125, arr_dest * 0.125,
                        (arr_avail / arr_tot.clamp_min(1.0)).clamp(0.0, 1.0),
                        (tot_stuck_b / 8.0).clamp(0.0, 2.0), shoot_gt_arr,
                        mel_wah, mel_cho, mel_ki,
                        # Regent Stars & General Potions/Shop/Combat (8 dims)
                        mel_cnt, _symlog(stars), _symlog(stars_g),
                        (n_pot_owned / pot_slots.clamp_min(1.0)).clamp(0.0, 1.0),
                        ((pot_slots > 0.0) & (n_pot_owned >= pot_slots)).float(),
                        n_pot_usable * 0.2, has_pot_offer.float(), is_shop_b,
                    ],
                    dim=1,
                ),  # 46 dims
                fc_g,  # 6 dims -> total 52 dims
            ],
            dim=1,
        )

        return {
            "pw_m": pw_m,
            "pw_bkt": pw_bkt,
            "pw_flags": pw_flags,
            "is_pow_f": is_pow_f,
            "v_bkt": v_bkt,
            "v_flags": v_flags,
            "is_var_f": is_var_f,
            "card_feat": card_feat,
            "relic_feat": relic_feat,
            "potion_feat": potion_feat,
            "cr_feat": cr_feat,
            "fc_feats": fc_feats,
            "fc_g": fc_g,
            "map_dp_feat": map_dp_feat,
            "option_feat": option_feat,
            "glob_res": glob_res,
            "arr_bkt": arr_bkt,
            "mel_bits": mel_bits,
            "deck_dens_b": deck_dens_b,
            # Named scalars for systematic teacher-parity verification
            "stuck_per_row": stuck_per_row,
            "end_pass_per_row": end_pass_per_row,
            "next_pass_per_row": next_pass_per_row,
            "tot_stuck_b": tot_stuck_b,
            "front_evo": front_evo,
            "front_dark_evo": front_dark_evo,
            "dark_can_kill": dark_can_kill,
            "frost_pas": frost_pas,
            "light_pas": light_pas,
            "glass_pas": glass_pas,
            "overflow_evo_blk": overflow_evo_blk,
            "overflow_evo_eng": overflow_evo_eng,
            "last_orb_evo": last_orb_evo,
            "pet_hp_b": pet_hp_b,
            "n_doom_lethal_b": n_doom_lethal_b,
            "arr_avail": arr_avail,
            "arr_away": arr_away,
            "arr_dest": arr_dest,
            "shoot_gt_arr": shoot_gt_arr,
            "stars": stars,
            "stars_g": stars_g,
            "rem_price_b": rem_price_b,
        }

    def forward(
        self,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        edges: Tensor,
        dest: Tensor,
        B: int,
        T: int,
        out_dtype: torch.dtype,
        *,
        has_map_nodes: bool = True,
        has_options: bool = True,
        has_forecast: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute clean general mech residuals:
        Returns `(ent_delta (M, d), global_pre_delta (B, d), global_post_delta (B, d))`."""
        with torch.no_grad():
            f = self._compute_raw_features(types, raw, rel, edges, dest, B, T)

        pw_in = torch.cat(
            [
                f["pw_m"].to(out_dtype),
                self.pw_amt_emb(f["pw_bkt"]).to(out_dtype) * f["is_pow_f"].to(out_dtype),
                f["pw_flags"].to(out_dtype),
            ],
            dim=1,
        )
        var_in_t = torch.cat(
            [self.var_val_emb(f["v_bkt"]).to(out_dtype) * f["is_var_f"].to(out_dtype), f["v_flags"].to(out_dtype)],
            dim=1,
        )

        ent_delta = self.project_entity_features(
            pw_in,
            var_in_t,
            f["card_feat"],
            f["relic_feat"],
            f["potion_feat"],
            f["cr_feat"],
            f["fc_feats"] if has_forecast else None,
            f["map_dp_feat"] if has_map_nodes else None,
            f["option_feat"] if has_options else None,
            out_dtype,
        )

        g_in = torch.cat(
            [
                f["glob_res"].to(out_dtype),
                self.arrow_emb(f["arr_bkt"]).to(out_dtype),
                self.melody_emb(f["mel_bits"].long()).to(out_dtype),
                f["deck_dens_b"].to(out_dtype),
            ],
            dim=1,
        )
        return ent_delta, self.global_in(g_in), self.global_post(g_in)
