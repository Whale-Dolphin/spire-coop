"""Multi-seat student network & centralized team critic built on `SpireToE2EStudent`.

Design principles (`multiplayer_design.md` §3.1-3.3):
  1. Wraps `feature_redesign/spire_e2e_student.py`'s `SpireToE2EStudent` without modifying
     any file in `feature_redesign/`, `spirenet/`, or `spire-mentor/`.
  2. Decentralized Actor (`MultiSeatSpireStudent`):
     - Relative seat embedding: `0=none, 1=self, 2=ally_1, 3=ally_2, 4=ally_3`
       (invariant to absolute seat index; shared weights across all 6 characters and all seats).
     - Relative-seat ordered enemy intent/forecast damage features.
     - Seat-count FiLM conditioning on every Transformer block's RMSNorms (`n_seats in {2,3,4}`;
       exact zero vector for `n_seats == 1`).
     - GLOBAL 52-59 (`SEAT_SCREEN0..3` via `coop_screen_emb`; `SEAT_STATUS0..3` already decoded
       by `spire.tokenize` when `coop_features=True`).
     - Communication mode inputs: `comm_flag_emb` (`0=solo, 1=comm_off, 2=comm_on`), teammate
       private option tokens (`comm_opt`), and teammate top-k action intent tokens (`comm_int`).
     - `WAIT` combat action token appended at column `A` when `wait_legal` is provided.
  3. Strict zero-initialization of ALL newly added parameters:
     - Every new parameter tensor is initialized to exact `0.0` (with non-zero input features
       so gradients are immediately non-zero on step 1 with zero dead-zero saddle points).
     - On 1-seat inputs (`mp_extras=None` or `n_seats==1` without `WAIT`/comm tokens),
       outputs are bit-exact identical (`max_abs_diff == 0.0`) to the wrapped `SpireToE2EStudent`.
  4. Centralized Team Critic (`CentralizedTeamCritic`):
     - Training-only module reading the full-team observation (`ViewMode.TEAM` + all seats'
       private options), predicting team value (`v_team`) and team win probability logit
       (`pwin_logit`). Strictly isolated from Actor logits (CTDE).
"""
from __future__ import annotations

from spire_coop.config import (
    default_catalog_path,
    default_vocab_path,
)
import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Ensure sibling repos are importable without mutating them
from spire.model import _take, embedding_bag_sum
from spire.schema import (
    ActionCol,
    ArrowCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    ForecastCol,
    G,
    HandFlag,
    IntentCol,
    OptionCol,
    OrbCol,
    PotionCol,
    PowerCol,
    RelicCol,
    SeatCol,
    Verb,
    Zone,
)
from spire.tokenize import CALC_ENTS, SYMLOG_CLIP, Batch, Ent, TokenLayout
from spire.vocab import Catalog, Vocab

from spire_coop.models.mp_coop_catalog import MpCoopCatalog, build_mp_coop_catalog

from spire_coop.models.solo_student import (
    SpireToE2EStudent,
    StudentConfig,
    StudentOut,
    map_spire_action_to_e2e_kind,
)

_COOP_CATALOG_CACHE: dict[int, MpCoopCatalog] = {}


def _get_coop_catalog(
    layout: TokenLayout,
    catalog: Catalog | None = None,
    vocab: Vocab | None = None,
) -> MpCoopCatalog:
    """Resolve & cache `MpCoopCatalog` by vocab hash without touching `spirenet/`."""
    eff_vocab = vocab if vocab is not None else getattr(layout, "vocab", None)
    if eff_vocab is None:
        default_vocab_p = default_vocab_path()
        if default_vocab_p.is_file():
            try:
                eff_vocab = Vocab.load(str(default_vocab_p))
            except Exception:
                eff_vocab = None
    vh = int(eff_vocab.hash) if eff_vocab is not None else -1
    if catalog is None and vh in _COOP_CATALOG_CACHE:
        return _COOP_CATALOG_CACHE[vh]
    eff_cat = catalog
    if eff_cat is None and eff_vocab is not None:
        default_cat_p = default_catalog_path()
        if default_cat_p.is_file():
            try:
                eff_cat = Catalog.load(str(default_cat_p), eff_vocab)
            except Exception:
                eff_cat = None
    mc = build_mp_coop_catalog(eff_vocab, eff_cat)
    if vh >= 0 and eff_cat is not None:
        _COOP_CATALOG_CACHE[vh] = mc
    return mc

# Relative seat IDs: 0=none/neutral, 1=self, 2=ally_1, 3=ally_2, 4=ally_3
REL_SEAT_NONE = 0
REL_SEAT_SELF = 1
N_REL_SEATS = 5

# Communication mode IDs: 0=solo/unspec, 1=comm_off, 2=comm_on
COMM_MODE_SOLO = 0
COMM_MODE_OFF = 1
COMM_MODE_ON = 2

COMM_OPT_CONT_DIM = 4

# Privileged teammate role type IDs (STRICTLY for CentralizedTeamCritic; NEVER fed to Actor)
CRITIC_ROLE_NONE = 0
CRITIC_ROLE_CLEAN = 1
CRITIC_ROLE_EPS = 2
CRITIC_ROLE_SUBOPT = 3
CRITIC_ROLE_OLD_CKPT = 4
CRITIC_ROLE_IMPATIENT = 5
CRITIC_ROLE_GREEDY_ATK = 6
CRITIC_ROLE_GREEDY_DEF = 7
N_CRITIC_ROLE_TYPES = 8

_AUX_TYPE_TO_CRITIC_ROLE: dict[str, int] = {
    "current": CRITIC_ROLE_CLEAN,
    "clean": CRITIC_ROLE_CLEAN,
    "eps_random": CRITIC_ROLE_EPS,
    "eps": CRITIC_ROLE_EPS,
    "suboptimal": CRITIC_ROLE_SUBOPT,
    "subopt": CRITIC_ROLE_SUBOPT,
    "old_ckpt": CRITIC_ROLE_OLD_CKPT,
    "biased_impatient": CRITIC_ROLE_IMPATIENT,
    "biased_greedy_atk": CRITIC_ROLE_GREEDY_ATK,
    "biased_greedy_def": CRITIC_ROLE_GREEDY_DEF,
}


def aux_type_to_critic_role_id(aux_type: str) -> int:
    """Map rollout `aux_type` string into discrete Critic-only teammate role id."""
    return int(_AUX_TYPE_TO_CRITIC_ROLE.get(str(aux_type), CRITIC_ROLE_CLEAN))


def compute_rel_seat_id(entity_seat: int, acting_seat: int, n_seats: int) -> int:
    """Map absolute `entity_seat` into relative seat ID: 0=none, 1=self, 2..4=ally_1..3."""
    if n_seats <= 1 or entity_seat < 0 or entity_seat >= n_seats:
        return REL_SEAT_NONE
    if entity_seat == acting_seat:
        return REL_SEAT_SELF
    return 1 + ((entity_seat - acting_seat) % n_seats)


@dataclass(frozen=True)
class MultiSeatConfig:
    """Configuration for `MultiSeatSpireStudent`."""

    comm_top_k: int = 3
    use_rel_seat: bool = True
    use_rel_intent_dmg: bool = True
    use_coop_screen: bool = True
    use_seat_count_film: bool = True
    use_comm: bool = True
    use_wait_action: bool = True
    use_opt_vote: bool = True
    use_mend_features: bool = True
    use_act_tgt_role: bool = True
    use_wait_state_features: bool = True
    use_coop_summary_features: bool = True

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class CommPrivateOption:
    """One private-screen option of a seat (card reward, shop item, rest option, event choice)."""

    seat: int
    screen_kind: int
    option_kind: int
    entity_cat: str = ""
    entity_vocab_id: int = 0
    price: int = -1
    amount: int = 0
    flags: int = 0


@dataclass
class SingleSeatExtras:
    """Per-sample multi-seat metadata before collation into `MultiSeatExtras`.

    Note: `comm_intents` (teammate neural logits/top-k plans) has been removed per user decision
    to eliminate the Train-Deploy Gap with human teammates; only in-game visible information
    (`comm_options` when `comm_mode == COMM_MODE_ON`, plus `waiting_rel_seats` / `wait_streak`)
    is passed to the decentralized Actor.
    """

    acting_seat: int
    n_seats: int
    comm_mode: int = COMM_MODE_SOLO
    seat_action_mask: np.ndarray | None = None  # bool[A_sh]
    wait_legal: bool | None = None  # None => solo shape [A]; bool => multiplayer shape [A+1]
    comm_options: list[CommPrivateOption] = field(default_factory=list)
    waiting_rel_seats: tuple[bool, ...] | None = None  # length n_seats, indexed by rel_seat 0..n_seats-1
    wait_streak: int = 0
    max_wait_streak: int = 64


@dataclass
class MultiSeatExtras:
    """Batched multi-seat tensors passed to `MultiSeatSpireStudent`."""

    acting_seat: Tensor  # [B] int64
    n_seats: Tensor  # [B] int64
    comm_mode: Tensor  # [B] int64 (0=solo, 1=off, 2=on)
    seat_action_mask: Tensor | None = None  # [B, A] bool (True = legal for acting seat)
    wait_legal: Tensor | None = None  # [B] bool (if not None, appends WAIT column at index A)
    # Teammate private option tokens (present iff M_opt > 0)
    comm_opt_rel_seat: Tensor | None = None  # [B, M_opt] int64 (0..4)
    comm_opt_screen: Tensor | None = None  # [B, M_opt] int64 (0..15)
    comm_opt_kind: Tensor | None = None  # [B, M_opt] int64 (0..8)
    comm_opt_entity_id: Tensor | None = None  # [B, M_opt] int64 (global row in layout)
    comm_opt_cont: Tensor | None = None  # [B, M_opt, 4] float32
    comm_opt_mask: Tensor | None = None  # [B, M_opt] bool
    # In-game WAIT state features (waiting relative seats & consecutive wait streak)
    waiting_rel_seats: Tensor | None = None  # [B, 4] bool
    wait_streak_frac: Tensor | None = None  # [B] float32 in [0, 1]
    # CPU-precomputed metadata (eliminates GPU->CPU .any() syncs when set)
    has_mp: bool | None = None
    all_solo_comm: bool | None = None

    def to(self, device: torch.device | str) -> "MultiSeatExtras":
        dev = torch.device(device)
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            kwargs[f.name] = v.to(dev, non_blocking=True) if torch.is_tensor(v) else v
        return MultiSeatExtras(**kwargs)


def _symlog_scalar(x: float) -> float:
    val = float(np.sign(x) * np.log1p(abs(x)))
    return float(np.clip(val, -SYMLOG_CLIP, SYMLOG_CLIP))


def resolve_global_entity_row(layout: TokenLayout, cat: str, vocab_id: int) -> int:
    """Resolve `(category, vocab_id)` into `layout`'s unified learned ID table row (0 if absent)."""
    if not cat or vocab_id <= 0:
        return 0
    reg = layout.regions.get(cat)
    if reg is None:
        return 0
    off, rows = reg
    if 0 < vocab_id < rows:
        return off + int(vocab_id)
    return 0


def collate_mp_extras(
    extras_list: Sequence[SingleSeatExtras],
    layout: TokenLayout,
    max_actions: int,
    device: torch.device | str = "cpu",
    *,
    force_wait_slot: bool | None = None,
    pin_memory: bool = False,
) -> MultiSeatExtras:
    """Collate per-sample `SingleSeatExtras` into a batched `MultiSeatExtras`."""
    B = len(extras_list)
    dev = torch.device(device)
    use_pin = bool(pin_memory) and torch.cuda.is_available()

    def _arr_to_dev(arr: np.ndarray) -> Tensor:
        t = torch.from_numpy(arr)
        if use_pin:
            t = t.pin_memory()
        return t.to(dev, non_blocking=use_pin) if dev.type != "cpu" else t
    acting_seat = np.zeros(B, dtype=np.int64)
    n_seats = np.ones(B, dtype=np.int64)
    comm_mode = np.zeros(B, dtype=np.int64)

    has_seat_mask = any(e.seat_action_mask is not None for e in extras_list)
    seat_mask_np = np.ones((B, max_actions), dtype=np.bool_) if has_seat_mask else None

    if force_wait_slot is None:
        has_wait_slot = any(e.wait_legal is not None for e in extras_list)
    else:
        has_wait_slot = bool(force_wait_slot)
    wait_legal_np = np.zeros(B, dtype=np.bool_) if has_wait_slot else None

    max_opt = 0
    filtered_opts: list[list[CommPrivateOption]] = []
    has_wait_state = any(
        (e.waiting_rel_seats is not None and any(e.waiting_rel_seats)) or int(e.wait_streak) > 0
        for e in extras_list
    )
    wait_rel_np = np.zeros((B, 4), dtype=np.bool_) if (has_wait_state or has_wait_slot) else None
    wait_streak_np = np.zeros(B, dtype=np.float32) if (has_wait_state or has_wait_slot) else None

    for i, e in enumerate(extras_list):
        acting_seat[i] = int(e.acting_seat)
        n_seats[i] = int(e.n_seats)
        comm_mode[i] = int(e.comm_mode)
        if seat_mask_np is not None:
            if e.seat_action_mask is not None:
                m = np.asarray(e.seat_action_mask, dtype=np.bool_)
                n_copy = min(max_actions, len(m))
                seat_mask_np[i, :] = False
                seat_mask_np[i, :n_copy] = m[:n_copy]
            # else leave True up to batch["act_mask"]
        if wait_legal_np is not None:
            wait_legal_np[i] = bool(e.wait_legal) if e.wait_legal is not None else False
        if wait_rel_np is not None and e.waiting_rel_seats is not None:
            for r_idx, flag in enumerate(e.waiting_rel_seats[:4]):
                wait_rel_np[i, r_idx] = bool(flag)
        if wait_streak_np is not None:
            denom = max(1, int(e.max_wait_streak))
            wait_streak_np[i] = float(np.clip(float(e.wait_streak) / float(denom), 0.0, 1.0))

        # Only include teammate private-screen option tokens when comm_mode == COMM_MODE_ON and n_seats > 1
        if e.comm_mode == COMM_MODE_ON and e.n_seats > 1:
            opts = [o for o in e.comm_options if o.seat != e.acting_seat]
        else:
            opts = []
        filtered_opts.append(opts)
        if len(opts) > max_opt:
            max_opt = len(opts)

    kwargs: dict[str, Any] = {
        "acting_seat": _arr_to_dev(acting_seat),
        "n_seats": _arr_to_dev(n_seats),
        "comm_mode": _arr_to_dev(comm_mode),
        "seat_action_mask": _arr_to_dev(seat_mask_np) if seat_mask_np is not None else None,
        "wait_legal": _arr_to_dev(wait_legal_np) if wait_legal_np is not None else None,
        "waiting_rel_seats": _arr_to_dev(wait_rel_np) if wait_rel_np is not None else None,
        "wait_streak_frac": _arr_to_dev(wait_streak_np) if wait_streak_np is not None else None,
        "has_mp": bool((n_seats > 1).any()),
        "all_solo_comm": bool((comm_mode == COMM_MODE_SOLO).all()),
    }

    if max_opt > 0:
        o_rs = np.zeros((B, max_opt), dtype=np.int64)
        o_sc = np.zeros((B, max_opt), dtype=np.int64)
        o_kd = np.zeros((B, max_opt), dtype=np.int64)
        o_id = np.zeros((B, max_opt), dtype=np.int64)
        o_ct = np.zeros((B, max_opt, COMM_OPT_CONT_DIM), dtype=np.float32)
        o_mk = np.zeros((B, max_opt), dtype=np.bool_)
        for i, opts in enumerate(filtered_opts):
            act_s = int(acting_seat[i])
            ns = int(n_seats[i])
            for j, o in enumerate(opts):
                o_rs[i, j] = compute_rel_seat_id(o.seat, act_s, ns)
                o_sc[i, j] = max(0, min(15, int(o.screen_kind)))
                o_kd[i, j] = max(0, min(8, int(o.option_kind)))
                o_id[i, j] = resolve_global_entity_row(layout, o.entity_cat, o.entity_vocab_id)
                o_ct[i, j, 0] = _symlog_scalar(float(o.price) * 0.1) if o.price >= 0 else 0.0
                o_ct[i, j, 1] = 1.0 if o.price < 0 else 0.0
                o_ct[i, j, 2] = _symlog_scalar(float(o.amount))
                o_ct[i, j, 3] = float(o.flags & 0xFF) / 255.0
                o_mk[i, j] = True
        kwargs.update(
            comm_opt_rel_seat=_arr_to_dev(o_rs),
            comm_opt_screen=_arr_to_dev(o_sc),
            comm_opt_kind=_arr_to_dev(o_kd),
            comm_opt_entity_id=_arr_to_dev(o_id),
            comm_opt_cont=_arr_to_dev(o_ct),
            comm_opt_mask=_arr_to_dev(o_mk),
        )

    return MultiSeatExtras(**kwargs)


def _seat_slot_table(layout: TokenLayout) -> Tensor:
    """Build `[N_ENT]` lookup table mapping each `Ent` to its raw seat-column slot (-1 if none)."""
    tbl = torch.full((int(max(Ent)) + 1,), -1, dtype=torch.long)
    mapping = (
        (Ent.SEAT, SeatCol.SEAT),
        (Ent.CARD, CardCol.SEAT),
        (Ent.CREATURE, CreatureCol.SEAT),
        (Ent.RELIC, RelicCol.SEAT),
        (Ent.POTION, PotionCol.SEAT),
        (Ent.ORB, OrbCol.SEAT),
        (Ent.ARROW, ArrowCol.SEAT),
        (Ent.OPTION, OptionCol.SEAT),
        (Ent.ACTION, ActionCol.SEAT),
    )
    for ent, col in mapping:
        if ent in layout.slot_cols and len(layout.slot_cols[ent]) > 0:
            try:
                tbl[int(ent)] = layout.slot(ent, col)
            except (IndexError, KeyError):
                pass
    return tbl


class MultiSeatSpireStudent(nn.Module):
    """Multi-seat wrapper around `SpireToE2EStudent` with strictly zero-initialized new parameters.

    Every parameter not belonging to `self.base` is initialized to exact `0.0`, guaranteeing
    bit-exact equivalence with `self.base` on 1-seat inputs at initialization while providing
    non-zero step-1 gradients on 2-4 seat training batches.
    """

    _seat_slot_by_ent: Tensor
    _intent_dmg_slots: Tensor
    _forecast_dmg_slots: Tensor

    def __init__(
        self,
        base: SpireToE2EStudent,
        layout: TokenLayout,
        mp_cfg: MultiSeatConfig | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.mp_cfg = mp_cfg or MultiSeatConfig()
        self.layout_hash = layout.vocab_hash
        d = base.cfg.dim
        d_id = base.cfg.d_id

        self.register_buffer("_seat_slot_by_ent", _seat_slot_table(layout), persistent=False)
        self._seat_acts_slot = layout.derived_slot[Ent.SEAT]["acts"] if layout.coop_features else -1
        self._opt_flags_slot = layout.slot(Ent.OPTION, OptionCol.FLAGS) if Ent.OPTION in layout.slot_cols else -1
        self._cre_kind_slot = layout.slot(Ent.CREATURE, CreatureCol.KIND) if Ent.CREATURE in layout.slot_cols else -1
        self._cre_hp_slot = layout.slot(Ent.CREATURE, CreatureCol.HP) if Ent.CREATURE in layout.slot_cols else -1
        self._cre_max_hp_slot = layout.slot(Ent.CREATURE, CreatureCol.MAX_HP) if Ent.CREATURE in layout.slot_cols else -1
        self._cre_block_slot = layout.slot(Ent.CREATURE, CreatureCol.BLOCK) if Ent.CREATURE in layout.slot_cols else -1
        self._cre_alive_slot = layout.slot(Ent.CREATURE, CreatureCol.ALIVE) if Ent.CREATURE in layout.slot_cols else -1
        self._cre_model_slot = layout.slot(Ent.CREATURE, "model") if Ent.CREATURE in layout.slot_cols else -1
        self._seat_hp_slot = layout.slot(Ent.SEAT, SeatCol.HP) if Ent.SEAT in layout.slot_cols else -1
        self._seat_max_hp_slot = layout.slot(Ent.SEAT, SeatCol.MAX_HP) if Ent.SEAT in layout.slot_cols else -1
        self._seat_block_slot = layout.slot(Ent.SEAT, SeatCol.BLOCK) if Ent.SEAT in layout.slot_cols else -1
        self._seat_alive_slot = layout.slot(Ent.SEAT, SeatCol.ALIVE) if Ent.SEAT in layout.slot_cols else -1
        self._seat_ready_slot = (
            layout.slot(Ent.SEAT, SeatCol.READY_TO_END_TURN) if Ent.SEAT in layout.slot_cols else -1
        )
        self._card_zone_slot = layout.slot(Ent.CARD, CardCol.ZONE) if Ent.CARD in layout.slot_cols else -1
        self._card_id_slot = layout.slot(Ent.CARD, CardCol.CARD_ID) if Ent.CARD in layout.slot_cols else -1
        self._card_count_slot = layout.slot(Ent.CARD, CardCol.COUNT) if Ent.CARD in layout.slot_cols else -1
        self._card_hand_flags_slot = layout.slot(Ent.CARD, CardCol.HAND_FLAGS) if Ent.CARD in layout.slot_cols else -1
        self._pow_id_slot = layout.slot(Ent.POWER, PowerCol.POWER_ID) if Ent.POWER in layout.slot_cols else -1
        self._pow_amt_slot = layout.slot(Ent.POWER, PowerCol.AMOUNT) if Ent.POWER in layout.slot_cols else -1
        self._g_players_alive_slot = layout.slot(Ent.GLOBAL, G.PLAYERS_ALIVE) if Ent.GLOBAL in layout.slot_cols else -1
        self._enemy_model_off = int(layout.creature_off[int(CreatureKind.ENEMY)])

        # Static multiplayer collaboration catalog lookup tables (non-persistent buffers; zero spirenet/ edits!)
        coop_cat = _get_coop_catalog(layout)
        self._vuln_power_id = int(coop_cat.vuln_power_id)
        self._weak_power_id = int(coop_cat.weak_power_id)
        self._artifact_power_id = int(coop_cat.artifact_power_id)
        self.register_buffer("_card_is_vuln", torch.from_numpy(coop_cat.card_is_vuln), persistent=False)
        self.register_buffer("_card_is_weak", torch.from_numpy(coop_cat.card_is_weak), persistent=False)
        self.register_buffer("_card_is_other_debuff", torch.from_numpy(coop_cat.card_is_other_debuff), persistent=False)
        self.register_buffer("_card_is_attack", torch.from_numpy(coop_cat.card_is_attack), persistent=False)
        self.register_buffer("_card_is_zma", torch.from_numpy(coop_cat.card_is_zero_or_multi_atk), persistent=False)
        self.register_buffer("_card_is_team_buff", torch.from_numpy(coop_cat.card_is_team_buff), persistent=False)
        self.register_buffer("_monster_solo_hp_a8", torch.from_numpy(coop_cat.monster_solo_hp_a8), persistent=False)
        self._a_verb_slot = layout.slot(Ent.ACTION, ActionCol.VERB) if Ent.ACTION in layout.slot_cols else -1
        self._a_aux_slot = layout.slot(Ent.ACTION, ActionCol.AUX) if Ent.ACTION in layout.slot_cols else -1
        # Dynamically find which FeatureDecoder id column encodes ActionCol.AUX (CrystalSphereToolType)
        # so we can zero it for REST MEND actions without touching spire/tokenize.py (teachers stay untouched!).
        self._a_aux_id_pos = -1
        if self._a_aux_slot >= 0 and hasattr(base, "decoder") and hasattr(base.decoder, "id_slot"):
            act_id_slots = base.decoder.id_slot[int(Ent.ACTION)].tolist()
            act_id_offs = base.decoder.id_off[int(Ent.ACTION)].tolist()
            for pos_i, (sl_i, off_i) in enumerate(zip(act_id_slots, act_id_offs)):
                if int(sl_i) == int(self._a_aux_slot) and int(off_i) > 0:
                    self._a_aux_id_pos = int(pos_i)
                    break

        # Intent & Forecast per-seat damage slots for relative-seat reordering
        intent_slots = [layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0 + s) for s in range(4)]
        self._intent_hits_slot = layout.slot(Ent.INTENT, IntentCol.HITS)
        self.register_buffer("_intent_dmg_slots", torch.tensor(intent_slots, dtype=torch.long), persistent=False)
        if layout.forecast and Ent.FORECAST in layout.slot_cols:
            fc_slots = [layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT0 + s) for s in range(4)]
            self._forecast_hits_slot = layout.slot(Ent.FORECAST, ForecastCol.HITS)
            self.register_buffer("_forecast_dmg_slots", torch.tensor(fc_slots, dtype=torch.long), persistent=False)
        else:
            self._forecast_hits_slot = -1
            self.register_buffer("_forecast_dmg_slots", torch.full((4,), -1, dtype=torch.long), persistent=False)

        # ---- Newly added multi-seat parameters (ALL strictly zero-initialized) ----

        # 1. Relative seat embedding (0=none, 1=self, 2=ally_1, 3=ally_2, 4=ally_3)
        self.rel_seat_emb = nn.Embedding(N_REL_SEATS, d, padding_idx=0)

        # 2. Relative-seat ordered enemy intent/forecast damage projection (12 -> d)
        self.rel_intent_dmg_proj = nn.Linear(12, d, bias=False)

        # 3. GLOBAL 52-55 SEAT_SCREEN0..3 embedding (packed in Ent.SEAT's derived `acts` slot)
        self.coop_screen_emb = nn.Embedding(16, d, padding_idx=0)

        # 4. Seat-count FiLM conditioning on each Transformer block's two RMSNorms.
        # Input is 3-dim indicator [n_seats==2, n_seats==3, n_seats==4] (exact [0,0,0] for 1-seat!),
        # so zero-initialized weights give exact 0 delta at init AND non-zero gradients on step 1.
        self.seat_film = nn.ModuleList(
            nn.Linear(3, 4 * d, bias=False) for _ in range(base.cfg.n_layers)
        )

        # 5. Communication mode flag embedding (0=solo, 1=comm_off, 2=comm_on)
        self.comm_flag_emb = nn.Embedding(3, d, padding_idx=0)

        # 6. Teammate private option token projection (single zero-init linear over base id + one-hots + cont)
        comm_opt_in = d_id + 4 + 16 + 9 + COMM_OPT_CONT_DIM
        self.comm_opt_proj = nn.Linear(comm_opt_in, d, bias=False)

        # 7. WAIT action token parameters (keep `wait_opt_proj` 2*d->d for M1 ckpt compatibility;
        #    add separate zero-init `wait_state_emb` on Ent.SEAT and `wait_feat_proj` on h_wait!)
        self.wait_opt_emb = nn.Parameter(torch.zeros(d))
        self.wait_opt_proj = nn.Linear(2 * d, d, bias=False)
        self.wait_kind_emb = nn.Parameter(torch.zeros(d))
        self.wait_logit_bias = nn.Parameter(torch.zeros(()))
        self.wait_state_emb = nn.Embedding(2, d, padding_idx=0)
        self.wait_feat_proj = nn.Linear(6, d, bias=False)

        # 8. M2 audit new features (ALL strictly zero-initialized; zero impact on 1-seat or M1 init):
        #    (a) OptionCol.FLAGS bits 7-10 (VOTE_SEAT0..3, seat-rotated) -> 6-dim on Ent.OPTION
        self.opt_vote_proj = nn.Linear(6, d, bias=False)
        #    (b) Dedicated MEND target features [tgt_hp_ratio, missing_ratio, eff_heal_ratio, is_lowest_ally]
        self.mend_tgt_proj = nn.Linear(4, d, bias=False)
        self.mend_act_emb = nn.Parameter(torch.zeros(d))
        #    (c) Action target role embedding: 0=none/enemy, 1=self, 2=ally_player, 3=ally_pet
        self.act_tgt_role_emb = nn.Embedding(4, d, padding_idx=0)

        # 9. M2 collaboration summary features (ANALYSIS_mp_coop_buffs_debuffs_20261209.md §3.2):
        #    ALL strictly zero-initialized and multiplied by (n_seats > 1) -> exact 0.0 on 1-seat!
        self.ally_combat_summary_proj = nn.Linear(10, d, bias=False)
        self.wait_synergy_proj = nn.Linear(4, d, bias=False)
        self.enemy_mp_scale_proj = nn.Linear(8, d, bias=False)
        self.seat_deck_profile_proj = nn.Linear(6, d, bias=False)

        self.zero_init_mp_params()

    def load_mp_state_dict(
        self,
        sd: Mapping[str, Tensor],
        *,
        strict_base: bool = True,
    ) -> tuple[list[str], list[str]]:
        """Load a `mp_spire_student/1` state_dict with forward/backward compatibility.

        Handles:
          - Legacy M1 checkpoints containing obsolete `comm_int_proj.*` keys (safely ignored).
          - Legacy M1 checkpoints missing newly added zero-init M2 feature layers
            (`opt_vote_proj`, `mend_tgt_proj`, `mend_act_emb`, `act_tgt_role_emb`,
            `wait_state_emb`, `wait_feat_proj`), keeping them at exact 0.0.
          - Strictly enforces ALL `self.base.*` keys match when `strict_base=True`.
        """
        cleaned = {
            k.removeprefix("_orig_mod."): v
            for k, v in sd.items()
            if not k.removeprefix("_orig_mod.").startswith("comm_int_proj.")
        }
        res = self.load_state_dict(cleaned, strict=False)
        missing = list(res.missing_keys)
        unexpected = list(res.unexpected_keys)
        if strict_base:
            bad_missing = [k for k in missing if k.startswith("base.")]
            if bad_missing:
                raise RuntimeError(f"Missing required base student keys in checkpoint: {bad_missing[:8]}")
        if unexpected:
            raise RuntimeError(f"Unexpected non-legacy keys in multi-seat checkpoint: {unexpected[:8]}")
        return missing, unexpected

    @torch.no_grad()
    def zero_init_mp_params(self) -> None:
        """Strictly zero-initialize every newly added multi-seat parameter."""
        for p in self.mp_parameters():
            p.zero_()

    def mp_parameters(self) -> list[nn.Parameter]:
        """Return only the newly added multi-seat parameters (excluding `self.base`)."""
        base_ids = {id(p) for p in self.base.parameters()}
        return [p for p in self.parameters() if id(p) not in base_ids]

    def base_parameters(self) -> list[nn.Parameter]:
        return list(self.base.parameters())

    @classmethod
    def from_solo_student(
        cls,
        base: SpireToE2EStudent,
        layout: TokenLayout,
        mp_cfg: MultiSeatConfig | None = None,
    ) -> "MultiSeatSpireStudent":
        """Wrap an existing solo `SpireToE2EStudent` with zero-initialized multi-seat extensions."""
        return cls(base, layout, mp_cfg=mp_cfg)

    def _compute_rel_seat_for_rows(
        self,
        row_types: Tensor,
        row_raw: Tensor,
        row_b: Tensor,
        acting_seat: Tensor,
        n_seats: Tensor,
    ) -> Tensor:
        """Compute relative seat ID in `0..4` for a flat sequence of entity rows."""
        slots = self._seat_slot_by_ent[row_types.long()]
        has_slot = slots >= 0
        safe_slots = slots.clamp_min(0)
        ent_seat = row_raw.gather(1, safe_slots.unsqueeze(-1)).squeeze(-1).long()
        act_s = acting_seat[row_b]
        ns = n_seats[row_b]
        valid = has_slot & (ns > 1) & (ent_seat >= 0) & (ent_seat < ns)
        delta = torch.remainder(ent_seat - act_s, ns.clamp_min(1))
        return torch.where(valid, 1 + delta, torch.zeros_like(delta))

    def _compute_rel_intent_delta(
        self,
        types: Tensor,
        raw: Tensor,
        row_b: Tensor,
        acting_seat: Tensor,
        n_seats: Tensor,
        dtype: torch.dtype,
        *,
        sync_free: bool = False,
    ) -> Tensor:
        """Compute relative-seat ordered damage features for `Ent.INTENT` and `Ent.FORECAST`."""
        is_int = types == int(Ent.INTENT)
        has_fc = self._forecast_hits_slot >= 0
        is_fc = (types == int(Ent.FORECAST)) if has_fc else torch.zeros_like(is_int)
        mask = is_int | is_fc

        if sync_free:
            ns = n_seats[row_b]
            act_s = acting_seat[row_b]
            active_mask = mask & (ns > 1)
            dmg_i = raw[:, self._intent_dmg_slots].float()
            hits_i = raw[:, self._intent_hits_slot].float()
            if has_fc:
                is_f_sub = is_fc.unsqueeze(-1)
                dmg_f = raw[:, self._forecast_dmg_slots].float()
                hits_f = raw[:, self._forecast_hits_slot].float()
                dmg4 = torch.where(is_f_sub, dmg_f, dmg_i)
                hits = torch.where(is_fc, hits_f, hits_i)
            else:
                dmg4 = dmg_i
                hits = hits_i
            k_offs = torch.arange(4, device=types.device).unsqueeze(0)
            valid_slot = k_offs < ns.unsqueeze(1)
            abs_idx = torch.remainder(act_s.unsqueeze(1) + k_offs, ns.clamp_min(1).unsqueeze(1))
            rel_dmg = dmg4.gather(1, abs_idx)
            rel_dmg = torch.where(valid_slot, rel_dmg, torch.full_like(rel_dmg, -1.0))
            miss = (rel_dmg < 0).float()
            dmg_clean = rel_dmg.clamp_min(0.0)
            sym_dmg = torch.log1p(dmg_clean).clamp(max=SYMLOG_CLIP)
            sym_tot = torch.log1p(dmg_clean * hits.clamp_min(1.0).unsqueeze(1)).clamp(max=SYMLOG_CLIP)
            feats = torch.cat([sym_dmg, miss, sym_tot], dim=1) * active_mask.unsqueeze(1).float()
            return self.rel_intent_dmg_proj(feats.to(self.rel_intent_dmg_proj.weight.dtype)).to(dtype)

        if not bool(mask.any()):
            return raw.new_zeros((types.shape[0], self.base.cfg.dim), dtype=dtype)

        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        sub_t = types[idx]
        sub_raw = raw[idx]
        sub_b = row_b[idx]
        ns = n_seats[sub_b]
        act_s = acting_seat[sub_b]
        active_mp = ns > 1
        if not bool(active_mp.any()):
            return raw.new_zeros((types.shape[0], self.base.cfg.dim), dtype=dtype)

        # Gather raw dmg[0..3] and hits
        dmg_i = sub_raw[:, self._intent_dmg_slots].float()
        hits_i = sub_raw[:, self._intent_hits_slot].float()
        if has_fc:
            is_f_sub = (sub_t == int(Ent.FORECAST)).unsqueeze(-1)
            dmg_f = sub_raw[:, self._forecast_dmg_slots].float()
            hits_f = sub_raw[:, self._forecast_hits_slot].float()
            dmg4 = torch.where(is_f_sub, dmg_f, dmg_i)
            hits = torch.where(is_f_sub.squeeze(-1), hits_f, hits_i)
        else:
            dmg4 = dmg_i
            hits = hits_i

        # Reorder [0..3] into relative order [self, ally1, ally2, ally3]
        k_offs = torch.arange(4, device=types.device).unsqueeze(0)  # [1, 4]
        valid_slot = k_offs < ns.unsqueeze(1)
        abs_idx = torch.remainder(act_s.unsqueeze(1) + k_offs, ns.clamp_min(1).unsqueeze(1))
        rel_dmg = dmg4.gather(1, abs_idx)
        rel_dmg = torch.where(valid_slot, rel_dmg, torch.full_like(rel_dmg, -1.0))

        miss = (rel_dmg < 0).float()
        dmg_clean = rel_dmg.clamp_min(0.0)
        sym_dmg = torch.log1p(dmg_clean).clamp(max=SYMLOG_CLIP)
        sym_tot = torch.log1p(dmg_clean * hits.clamp_min(1.0).unsqueeze(1)).clamp(max=SYMLOG_CLIP)
        feats = torch.cat([sym_dmg, miss, sym_tot], dim=1)  # [M, 12]
        feats = feats * active_mp.unsqueeze(1).float()

        proj = self.rel_intent_dmg_proj(feats.to(self.rel_intent_dmg_proj.weight.dtype)).to(dtype)
        out = raw.new_zeros((types.shape[0], self.base.cfg.dim), dtype=dtype)
        out.index_copy_(0, idx, proj)
        return out

    def _encode_comm_tokens(
        self,
        mp_extras: MultiSeatExtras,
        id_table: Tensor,
        dtype: torch.dtype,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Encode optional teammate private options into extra Transformer tokens."""
        if mp_extras.comm_opt_mask is None or mp_extras.comm_opt_mask.shape[1] == 0:
            return None, None
        assert mp_extras.comm_opt_rel_seat is not None
        assert mp_extras.comm_opt_screen is not None
        assert mp_extras.comm_opt_kind is not None
        assert mp_extras.comm_opt_entity_id is not None
        assert mp_extras.comm_opt_cont is not None
        mask_o = mp_extras.comm_opt_mask
        e_id = F.embedding(mp_extras.comm_opt_entity_id.clamp(0, id_table.shape[0] - 1), id_table, padding_idx=0)
        rs_oh = F.one_hot((mp_extras.comm_opt_rel_seat - 1).clamp(0, 3), 4).to(e_id.dtype)
        rs_oh = rs_oh * (mp_extras.comm_opt_rel_seat > 0).unsqueeze(-1).to(e_id.dtype)
        sc_oh = F.one_hot(mp_extras.comm_opt_screen.clamp(0, 15), 16).to(e_id.dtype)
        kd_oh = F.one_hot(mp_extras.comm_opt_kind.clamp(0, 8), 9).to(e_id.dtype)
        feat = torch.cat([e_id, rs_oh, sc_oh, kd_oh, mp_extras.comm_opt_cont.to(e_id.dtype)], dim=-1)
        tok_o = self.comm_opt_proj(feat.to(self.comm_opt_proj.weight.dtype)).to(dtype)
        tok_o = tok_o * mask_o.unsqueeze(-1).to(dtype)
        return tok_o, mask_o

    def _is_solo_fast_path(
        self,
        batch: Batch,
        mp_extras: MultiSeatExtras | None,
        *,
        sync_free: bool = False,
    ) -> bool:
        """True when input is pure 1-seat solo with no WAIT slot and no comm tokens."""
        if mp_extras is None:
            return True
        if mp_extras.wait_legal is not None:
            return False
        if mp_extras.seat_action_mask is not None:
            return False
        if mp_extras.comm_opt_mask is not None and mp_extras.comm_opt_mask.shape[1] > 0:
            return False
        if mp_extras.has_mp is not None and mp_extras.all_solo_comm is not None:
            return (not mp_extras.has_mp) and mp_extras.all_solo_comm
        if sync_free:
            # Without CPU metadata, stay on general MP path (exact 0 delta on 1-seat) to avoid GPU sync.
            return False
        if bool((mp_extras.n_seats > 1).any()):
            return False
        if bool((mp_extras.comm_mode != COMM_MODE_SOLO).any()):
            return False
        return True

    def _sanitize_batch_for_base(self, batch: Batch, *, sync_free: bool = False) -> Batch:
        """Mask extension entity types (>= type_emb.num_embeddings, i.e. Ent.STRUCT_REF..PUB_PARENT_MENU)
        to PAD=0 when `base` has neither StructuredObs nor PublicInputsV2 enabled.

        Prevents `IndexError` in `spire_e2e_student.py:492 self.type_emb(dec_types)` on real
        SpireHost `flags=15131` frames without mutating `feature_redesign/spire_e2e_student.py`.
        """
        if self.base.structured_obs is not None or self.base.public_inputs_v2 is not None:
            return batch
        n_types = self.base.type_emb.num_embeddings
        types = batch["types"]
        if (not sync_free) and (not bool((types >= n_types).any())):
            return batch
        safe_batch = dict(batch)
        ext_mask = types >= n_types
        safe_batch["types"] = types.masked_fill(ext_mask, 0)
        if "rel" in batch:
            B, T = batch["tok_mask"].shape
            A = batch["act_mask"].shape[1]
            N = B * T + batch["kid_mask"].shape[0] + batch["var_mask"].shape[0] + B * A
            safe_batch["rel"] = batch["rel"].masked_fill(ext_mask.unsqueeze(-1), N)
        return safe_batch

    def _encode_trunk_input_mp(
        self,
        batch: Batch,
        mp_extras: MultiSeatExtras,
        *,
        sync_free: bool = False,
        skip_power_pad: bool = False,
    ) -> dict[str, Any]:
        """Front-end encoding mirroring `SpireToE2EStudent.encode_trunk_input` + multi-seat injections."""
        base = self.base
        tok_mask, act_mask = batch["tok_mask"], batch["act_mask"]
        B, T = tok_mask.shape
        A = act_mask.shape[1]
        Nk, Nv = batch["kid_mask"].shape[0], batch["var_mask"].shape[0]
        BT = B * T
        k0, v0, a0 = BT, BT + Nk, BT + Nk + Nv
        N = a0 + B * A
        d = base.cfg.dim

        types, dest = batch["types"], batch["dest"]
        raw = batch["raw"]
        rel = batch["rel"]
        edges = batch["edges"]

        # Unconditionally clamp/mask extension entity types (Ent.STRUCT_REF=25..PUB_PARENT_MENU=31)
        # before FeatureDecoder & type_emb (layout.n_types <= 25).
        n_type_rows = base.type_emb.num_embeddings
        dec_types = types.masked_fill(types >= n_type_rows, 0)
        ids, wide = base.decoder(dec_types, raw)
        # Audit §4.1 (#4b): strip mis-decoded CrystalSphereToolType embedding from REST MEND actions
        # (verb == CHOOSE_OPTION with AUX > 0) BEFORE embedding_bag_sum, without touching spire/tokenize.py!
        if (
            self.mp_cfg.use_mend_features
            and self._a_aux_id_pos >= 0
            and self._a_verb_slot >= 0
            and self._a_aux_slot >= 0
        ):
            is_mend_raw = (
                (types == int(Ent.ACTION))
                & (raw[:, self._a_verb_slot] == int(Verb.CHOOSE_OPTION))
                & (raw[:, self._a_aux_slot] > 0)
            )
            if sync_free:
                col_m = (torch.arange(ids.shape[1], device=ids.device) == self._a_aux_id_pos).unsqueeze(0)
                ids = torch.where(is_mend_raw.unsqueeze(-1) & col_m, torch.zeros_like(ids), ids)
            elif bool(is_mend_raw.any()):
                ids = ids.clone()
                ids[is_mend_raw, self._a_aux_id_pos] = 0
        wide_ah = wide[:, base._ah_lo : base._ah_hi] if base.ahead_in is not None else None
        wide_cc = wide[:, base._cc_lo : base._cc_hi] if base.calc_in is not None else None
        wide_fc = wide[:, base._fc_lo : base._fc_hi] if base.forecast_in is not None else None
        if base.forecast_in is not None or base.calc_in is not None or base.ahead_in is not None:
            wide = wide[:, : base._fc_lo]

        p_drop = base.cfg.id_dropout
        if self.training and p_drop > 0.0 and base.static.cats:
            drop = base.id_droppable[ids] & (torch.rand(ids.shape[0], 1, device=ids.device) < p_drop)
            ids = ids.masked_fill(drop, 0)

        table = torch.cat([base.ids.weight, base._get_static_rows(base.ids.weight)], dim=0)
        e_id = embedding_bag_sum(ids, table, base.bag_atomic)
        x = base.in_proj(torch.cat([e_id, wide.to(e_id.dtype)], dim=1)) + base.type_emb(dec_types)

        if base.forecast_in is not None and wide_fc is not None:
            x = torch.where((types == int(Ent.FORECAST)).unsqueeze(-1), x + base.forecast_in(wide_fc.to(x.dtype)), x)
        if base.calc_in is not None and wide_cc is not None:
            is_calc = (types >= int(Ent.TURN)) & (types <= int(Ent.ROUTE))
            x = torch.where(is_calc.unsqueeze(-1), x + base.calc_in(wide_cc.to(x.dtype)), x)
        if base.ahead_in is not None and wide_ah is not None:
            x = torch.where((types == int(Ent.AHEAD)).unsqueeze(-1), x + base.ahead_in(wide_ah.to(x.dtype)), x)

        # GLOBAL 52-55 SEAT_SCREEN0..3 embedding on Ent.SEAT rows (zero-init!)
        if self.mp_cfg.use_coop_screen and self._seat_acts_slot >= 0:
            is_seat_row = types == int(Ent.SEAT)
            if sync_free:
                scr = torch.where(is_seat_row, (raw[:, self._seat_acts_slot].long() >> 1) & 15, torch.zeros_like(types))
                x = x + self.coop_screen_emb(scr).to(x.dtype)
            elif bool(is_seat_row.any()):
                scr = torch.where(is_seat_row, (raw[:, self._seat_acts_slot].long() >> 1) & 15, 0)
                x = x + self.coop_screen_emb(scr).to(x.dtype)

        mech_pre_delta: Tensor | None = None
        mech_post_delta: Tensor | None = None
        if base.clean_mech is not None:
            cm_ent, cm_pre, cm_post = base.clean_mech(types, raw, rel, edges, dest, B, T, x.dtype)
            x = x + cm_ent
            mech_pre_delta = cm_pre
            mech_post_delta = cm_post

        # Scatter unpadded rows into padded layout [0..N-1]
        H = x.new_zeros(N + 2, d).index_copy(0, dest, x)[: N + 1]
        R = torch.full((N + 2, 3), N, dtype=torch.long, device=x.device).index_copy(0, dest, rel)[: N + 1]
        full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
        full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)

        # Relative-seat embedding on tokens [0..BT-1] and actions [a0..N-1], plus relative intent dmg on kids
        acting_seat = mp_extras.acting_seat.long()
        n_seats = mp_extras.n_seats.long()
        tok_b = torch.arange(BT, device=x.device) // T
        act_b = torch.arange(B * A, device=x.device) // A

        if self.mp_cfg.use_rel_seat:
            tok_rel_seat = self._compute_rel_seat_for_rows(full_types[:BT], full_raw[:BT], tok_b, acting_seat, n_seats)
            act_rel_seat = self._compute_rel_seat_for_rows(full_types[a0:N], full_raw[a0:N], act_b, acting_seat, n_seats)
            H_tok_rs = H[:BT] + self.rel_seat_emb(tok_rel_seat).to(H.dtype)
            H_act_rs = H[a0:N] + self.rel_seat_emb(act_rel_seat).to(H.dtype)
        else:
            tok_rel_seat = torch.zeros(BT, dtype=torch.long, device=x.device)
            H_tok_rs = H[:BT]
            H_act_rs = H[a0:N]

        # Audit §4.1 (#4a): decode OptionCol.FLAGS bits 7..10 (VOTE_SEAT0..3), rotated to relative seats!
        has_mp_cpu = mp_extras.has_mp
        if self.mp_cfg.use_opt_vote and self._opt_flags_slot >= 0:
            is_opt_tok = full_types[:BT] == int(Ent.OPTION)
            if sync_free:
                if has_mp_cpu is not False:
                    ns_o = n_seats[tok_b]
                    act_s_o = acting_seat[tok_b]
                    active_mp_o = is_opt_tok & (ns_o > 1)
                    o_flags = full_raw[:BT, self._opt_flags_slot].long()
                    vote_bits = (o_flags >> 7) & 15
                    k_offs = torch.arange(4, device=x.device).unsqueeze(0)
                    valid_k = k_offs < ns_o.unsqueeze(1)
                    abs_k = torch.remainder(act_s_o.unsqueeze(1) + k_offs, ns_o.clamp_min(1).unsqueeze(1))
                    rel_votes = (((vote_bits.unsqueeze(1) >> abs_k) & 1) & valid_k.long()).float()
                    other_sum = rel_votes[:, 1:].sum(dim=1, keepdim=True)
                    any_other = (other_sum > 0.0).float()
                    vote_feats = torch.cat([rel_votes, other_sum / 3.0, any_other], dim=1) * active_mp_o.unsqueeze(1).float()
                    H_tok_rs = H_tok_rs + self.opt_vote_proj(vote_feats.to(self.opt_vote_proj.weight.dtype)).to(H_tok_rs.dtype)
            elif bool(is_opt_tok.any()):
                opt_idx = torch.nonzero(is_opt_tok, as_tuple=False).squeeze(-1)
                opt_b = opt_idx // T
                ns_o = n_seats[opt_b]
                active_mp_o = ns_o > 1
                if bool(active_mp_o.any()):
                    act_s_o = acting_seat[opt_b]
                    o_flags = full_raw[opt_idx, self._opt_flags_slot].long()
                    vote_bits = (o_flags >> 7) & 15  # bit s = abs seat s voted
                    k_offs = torch.arange(4, device=x.device).unsqueeze(0)  # [1, 4]
                    valid_k = k_offs < ns_o.unsqueeze(1)
                    abs_k = torch.remainder(act_s_o.unsqueeze(1) + k_offs, ns_o.clamp_min(1).unsqueeze(1))
                    rel_votes = (((vote_bits.unsqueeze(1) >> abs_k) & 1) & valid_k.long()).float()  # [M, 4]
                    other_sum = rel_votes[:, 1:].sum(dim=1, keepdim=True)
                    any_other = (other_sum > 0.0).float()
                    vote_feats = torch.cat([rel_votes, other_sum / 3.0, any_other], dim=1)  # [M, 6]
                    vote_feats = vote_feats * active_mp_o.unsqueeze(1).float()
                    vote_delta = self.opt_vote_proj(vote_feats.to(self.opt_vote_proj.weight.dtype)).to(H_tok_rs.dtype)
                    H_tok_rs = H_tok_rs.index_add(0, opt_idx, vote_delta)

        # Audit §4.1 (#3): inject waiting_rel_seats embedding on Ent.SEAT tokens (zero-init!)
        if self.mp_cfg.use_wait_state_features and mp_extras.waiting_rel_seats is not None:
            if sync_free:
                if has_mp_cpu is not False:
                    is_seat_tok = (full_types[:BT] == int(Ent.SEAT)) & (tok_rel_seat >= 1) & (tok_rel_seat <= 4)
                    st_rel0 = (tok_rel_seat - 1).clamp(0, 3)
                    is_waiting_s = mp_extras.waiting_rel_seats[tok_b, st_rel0].long() * (is_seat_tok & (n_seats[tok_b] > 1)).long()
                    H_tok_rs = H_tok_rs + self.wait_state_emb(is_waiting_s).to(H_tok_rs.dtype)
            elif bool((n_seats > 1).any()):
                is_seat_tok = (full_types[:BT] == int(Ent.SEAT)) & (tok_rel_seat >= 1) & (tok_rel_seat <= 4)
                if bool(is_seat_tok.any()):
                    st_idx = torch.nonzero(is_seat_tok, as_tuple=False).squeeze(-1)
                    st_b = st_idx // T
                    st_rel0 = (tok_rel_seat[st_idx] - 1).clamp(0, 3)
                    is_waiting_s = mp_extras.waiting_rel_seats[st_b, st_rel0].long() * (n_seats[st_b] > 1).long()
                    H_tok_rs = H_tok_rs.index_add(0, st_idx, self.wait_state_emb(is_waiting_s).to(H_tok_rs.dtype))

        # Compute per-sample active (alive & not ready-to-end) ally count + lowest living ally HP ratio
        n_active_allies = torch.zeros(B, dtype=torch.float32, device=x.device)
        ally_min_hp_ratio = torch.ones(B, dtype=torch.float32, device=x.device)
        is_ally_seat_tok = (full_types[:BT] == int(Ent.SEAT)) & (tok_rel_seat >= 2)
        if sync_free:
            as_alive = (
                full_raw[:BT, self._seat_alive_slot] > 0
                if self._seat_alive_slot >= 0
                else torch.ones(BT, dtype=torch.bool, device=x.device)
            )
            if self._seat_ready_slot >= 0:
                as_not_ready = full_raw[:BT, self._seat_ready_slot] == 0
                active_f = (is_ally_seat_tok & as_alive & as_not_ready & (n_seats[tok_b] > 1)).float()
                n_active_allies = active_f.view(B, T).sum(dim=1)
            if self._seat_hp_slot >= 0 and self._seat_max_hp_slot >= 0:
                a_hp = full_raw[:BT, self._seat_hp_slot].float().clamp_min(0.0)
                a_mhp = full_raw[:BT, self._seat_max_hp_slot].float().clamp_min(1.0)
                a_ratio = torch.where(is_ally_seat_tok & as_alive, (a_hp / a_mhp).clamp(0.0, 1.0), torch.full_like(a_hp, 2.0))
                ally_min_hp_ratio = a_ratio.view(B, T).amin(dim=1).clamp(0.0, 1.0)
        elif bool(is_ally_seat_tok.any()):
            as_idx = torch.nonzero(is_ally_seat_tok, as_tuple=False).squeeze(-1)
            as_b = as_idx // T
            as_alive = (
                full_raw[as_idx, self._seat_alive_slot] > 0
                if self._seat_alive_slot >= 0
                else torch.ones_like(as_idx, dtype=torch.bool)
            )
            if self._seat_ready_slot >= 0:
                as_not_ready = full_raw[as_idx, self._seat_ready_slot] == 0
                active_f = (as_alive & as_not_ready & (n_seats[as_b] > 1)).float()
                n_active_allies = n_active_allies.index_add(0, as_b, active_f)
            if self._seat_hp_slot >= 0 and self._seat_max_hp_slot >= 0:
                a_hp = full_raw[as_idx, self._seat_hp_slot].float().clamp_min(0.0)
                a_mhp = full_raw[as_idx, self._seat_max_hp_slot].float().clamp_min(1.0)
                a_ratio = torch.where(as_alive, (a_hp / a_mhp).clamp(0.0, 1.0), torch.full_like(a_hp, 2.0))
                ally_min_hp_ratio.scatter_reduce_(0, as_b, a_ratio, reduce="amin", include_self=True)
                ally_min_hp_ratio = ally_min_hp_ratio.clamp(0.0, 1.0)

        # Extract per-sample GLOBAL fields early (also needed by coop summary features)
        g_idx = torch.arange(B, device=x.device) * T
        g_raw = full_raw[g_idx]
        is_combat = g_raw[:, base._g_in_combat] != 0
        g_kind = g_raw[:, base._g_kind]
        g_kind_sub = g_raw[:, base._g_kind_sub] & 15

        # ANALYSIS §3.2: 4 zero-init collaboration summary layers (strictly multiplied by n_seats > 1!)
        wait_synergy_feats = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
        if self.mp_cfg.use_coop_summary_features and (
            (sync_free and has_mp_cpu is not False) or ((not sync_free) and bool((n_seats > 1).any()))
        ):
            mp_b_f = (n_seats > 1).float()  # [B]
            in_cmb_mp_f = (is_combat & (n_seats > 1)).float()  # [B]
            card_n_lim = int(self._card_is_attack.shape[0]) - 1
            ally_mask_4 = torch.tensor([False, True, True, True], device=x.device).unsqueeze(0)  # [1, 4]

            if sync_free:
                # --- Zero-sync branchless collaboration summary (out-of-place index_add; 0 dynamo breaks) ---
                is_seat_all = (full_types[:BT] == int(Ent.SEAT)) & (tok_rel_seat >= 1) & (tok_rel_seat <= 4)
                sr_all = (tok_rel_seat - 1).clamp(0, 3)
                al_v = (
                    (full_raw[:BT, self._seat_alive_slot] > 0)
                    if self._seat_alive_slot >= 0
                    else torch.ones(BT, dtype=torch.bool, device=x.device)
                )
                rd_v = (
                    (full_raw[:BT, self._seat_ready_slot] != 0)
                    if self._seat_ready_slot >= 0
                    else torch.zeros(BT, dtype=torch.bool, device=x.device)
                )
                s_hp = (
                    full_raw[:BT, self._seat_hp_slot].float().clamp_min(0.0)
                    if self._seat_hp_slot >= 0
                    else torch.zeros(BT, dtype=torch.float32, device=x.device)
                )
                s_mhp = (
                    full_raw[:BT, self._seat_max_hp_slot].float().clamp_min(1.0)
                    if self._seat_max_hp_slot >= 0
                    else torch.ones(BT, dtype=torch.float32, device=x.device)
                )
                s_blk = (
                    full_raw[:BT, self._seat_block_slot].float().clamp_min(0.0)
                    if self._seat_block_slot >= 0
                    else torch.zeros(BT, dtype=torch.float32, device=x.device)
                )
                s_dst = torch.where(is_seat_all, tok_b * 4 + sr_all, torch.full_like(tok_b, B * 4))
                s_cols = torch.stack(
                    [
                        is_seat_all.float(),
                        (is_seat_all & al_v).float(),
                        (is_seat_all & al_v & (~rd_v) & is_combat[tok_b]).float(),
                        s_hp * is_seat_all.float(),
                        s_mhp * is_seat_all.float(),
                        s_blk * is_seat_all.float(),
                    ],
                    dim=-1,
                )
                s_buf = x.new_zeros((B * 4 + 1, 6), dtype=torch.float32).index_add(0, s_dst, s_cols)[: B * 4].view(B, 4, 6)
                has_s_b4 = s_buf[..., 0] > 0.5
                seat_alive = s_buf[..., 1] > 0.5
                seat_can_act = s_buf[..., 2] > 0.5
                seat_hp = s_buf[..., 3]
                seat_max_hp = torch.where(has_s_b4, s_buf[..., 4].clamp_min(1.0), torch.ones_like(s_buf[..., 4]))
                seat_block = s_buf[..., 5]

                # Enemy INTENT incoming damage [B, 4] (branchless over Nk)
                seat_inc_dmg = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                if Nk > 0:
                    is_int_k = full_types[k0:v0] == int(Ent.INTENT)
                    ik_owner = R[k0:v0, 0]
                    ik_b = torch.where(ik_owner < BT, ik_owner // T, torch.zeros_like(ik_owner))
                    ik_raw = full_raw[k0:v0]
                    ik_hits = ik_raw[:, self._intent_hits_slot].float().clamp_min(1.0)
                    ik_dmgs = ik_raw[:, self._intent_dmg_slots].float()
                    ik_valid_ns = n_seats[ik_b].clamp_min(1)
                    ik_act_s = acting_seat[ik_b]
                    k_offs = torch.arange(4, device=x.device).unsqueeze(0)
                    abs_k = torch.remainder(ik_act_s.unsqueeze(1) + k_offs, ik_valid_ns.unsqueeze(1))
                    rel_d = ik_dmgs.gather(1, abs_k).clamp_min(0.0) * ik_hits.unsqueeze(1)
                    valid_k = (k_offs < ik_valid_ns.unsqueeze(1)) & (is_int_k & (n_seats[ik_b] > 1)).unsqueeze(1)
                    seat_inc_dmg = seat_inc_dmg.index_add(0, ik_b, rel_d * valid_k.float())
                any_enemy_attacking = seat_inc_dmg.sum(dim=1) > 0.0
                net_unblocked = (seat_inc_dmg - seat_block).clamp_min(0.0)

                # Playable hand & deck profile counts [B, 4] via single batched index_add (branchless over BT)
                play_buf = torch.zeros((B, 4, 5), dtype=torch.float32, device=x.device)
                deck_buf = torch.zeros((B, 4, 7), dtype=torch.float32, device=x.device)
                if self._card_zone_slot >= 0 and self._card_id_slot >= 0:
                    is_card_mp = (
                        (full_types[:BT] == int(Ent.CARD))
                        & (tok_rel_seat >= 1)
                        & (tok_rel_seat <= 4)
                        & (n_seats[tok_b] > 1)
                    )
                    czone = full_raw[:BT, self._card_zone_slot].long()
                    cid = full_raw[:BT, self._card_id_slot].long().clamp(0, card_n_lim)
                    ccnt = (
                        full_raw[:BT, self._card_count_slot].float().clamp_min(1.0)
                        if self._card_count_slot >= 0
                        else torch.ones(BT, dtype=torch.float32, device=x.device)
                    )
                    cflags = (
                        full_raw[:BT, self._card_hand_flags_slot].long()
                        if self._card_hand_flags_slot >= 0
                        else torch.zeros(BT, dtype=torch.long, device=x.device)
                    )
                    c_is_v = self._card_is_vuln[cid].float()
                    c_is_w = self._card_is_weak[cid].float()
                    c_is_od = self._card_is_other_debuff[cid].float()
                    c_is_a = self._card_is_attack[cid].float()
                    c_is_zma = self._card_is_zma[cid].float()
                    c_is_tb = self._card_is_team_buff[cid].float()
                    in_cmb_c = is_combat[tok_b]

                    is_play_h = is_card_mp & (czone == int(Zone.HAND)) & ((cflags & int(HandFlag.CAN_PLAY)) != 0) & in_cmb_c
                    ph_dst = torch.where(is_play_h, tok_b * 4 + sr_all, torch.full_like(tok_b, B * 4))
                    ph_vals = torch.stack([c_is_v, c_is_w, c_is_od, c_is_a, c_is_tb], dim=-1) * is_play_h.unsqueeze(-1).float()
                    play_buf = x.new_zeros((B * 4 + 1, 5), dtype=torch.float32).index_add(0, ph_dst, ph_vals)[: B * 4].view(B, 4, 5)

                    is_deck_ooc = (~in_cmb_c) & (czone == int(Zone.DECK))
                    is_deck_cmb = in_cmb_c & (
                        (czone == int(Zone.HAND))
                        | (czone == int(Zone.DRAW))
                        | (czone == int(Zone.DISCARD))
                        | (czone == int(Zone.EXHAUST))
                    )
                    is_dk = is_card_mp & (is_deck_ooc | is_deck_cmb)
                    dk_dst = torch.where(is_dk, tok_b * 4 + sr_all, torch.full_like(tok_b, B * 4))
                    w_cnt = ccnt * is_dk.float()
                    dk_vals = torch.stack(
                        [w_cnt, w_cnt * c_is_a, w_cnt * c_is_v, w_cnt * c_is_w, w_cnt * c_is_od, w_cnt * c_is_tb, w_cnt * c_is_zma],
                        dim=-1,
                    )
                    deck_buf = x.new_zeros((B * 4 + 1, 7), dtype=torch.float32).index_add(0, dk_dst, dk_vals)[: B * 4].view(B, 4, 7)

                play_vuln, play_weak, play_odeb, play_atk, play_tbuf = play_buf.unbind(-1)
                deck_tot, deck_atk, deck_vuln, deck_weak, deck_odeb, deck_tbuf, deck_zma = deck_buf.unbind(-1)

                ally_inc = torch.where(ally_mask_4 & seat_alive, net_unblocked, torch.full_like(net_unblocked, -1.0))
                max_ally_inc = ally_inc.max(dim=1, keepdim=True).values
                is_most_threatened = (ally_mask_4 & seat_alive & (max_ally_inc > 0.0) & (net_unblocked >= max_ally_inc - 1e-4)).float()
                ally_act_atk = torch.where(ally_mask_4 & seat_can_act, play_atk, torch.full_like(play_atk, -1.0))
                max_ally_atk = ally_act_atk.max(dim=1, keepdim=True).values
                is_highest_atk_ally = (ally_mask_4 & seat_can_act & (max_ally_atk > 0.0) & (play_atk >= max_ally_atk - 1e-4)).float()

                seat_combat_feats = torch.stack(
                    [
                        seat_can_act.float(),
                        (play_vuln / 3.0).clamp(0.0, 2.0),
                        (play_weak / 3.0).clamp(0.0, 2.0),
                        (play_odeb / 3.0).clamp(0.0, 2.0),
                        (play_atk / 5.0).clamp(0.0, 2.0),
                        (play_tbuf / 3.0).clamp(0.0, 2.0),
                        (net_unblocked / seat_max_hp).clamp(0.0, 2.0),
                        (seat_alive & (net_unblocked >= seat_hp) & (net_unblocked > 0.0)).float(),
                        is_most_threatened,
                        is_highest_atk_ally,
                    ],
                    dim=-1,
                ) * in_cmb_mp_f.view(B, 1, 1)
                dk_denom = deck_tot.clamp_min(1.0)
                seat_deck_feats = torch.stack(
                    [
                        (deck_atk / dk_denom).clamp(0.0, 1.0),
                        (deck_vuln / 5.0).clamp(0.0, 2.0),
                        (deck_weak / 5.0).clamp(0.0, 2.0),
                        (deck_odeb / 5.0).clamp(0.0, 2.0),
                        (deck_tbuf / 5.0).clamp(0.0, 2.0),
                        (deck_zma / dk_denom).clamp(0.0, 1.0),
                    ],
                    dim=-1,
                ) * mp_b_f.view(B, 1, 1)

                # Project on compact [B, 4, D] first, then gather & mask onto Ent.SEAT + PLAYER Ent.CREATURE!
                sc_b4 = self.ally_combat_summary_proj(
                    seat_combat_feats.to(self.ally_combat_summary_proj.weight.dtype)
                ).to(H_tok_rs.dtype)
                sd_b4 = self.seat_deck_profile_proj(
                    seat_deck_feats.to(self.seat_deck_profile_proj.weight.dtype)
                ).to(H_tok_rs.dtype)
                sc_tok = sc_b4[tok_b, sr_all]
                sd_tok = sd_b4[tok_b, sr_all]
                if self._cre_kind_slot >= 0:
                    is_player_cre = (
                        (full_types[:BT] == int(Ent.CREATURE))
                        & (full_raw[:BT, self._cre_kind_slot] == int(CreatureKind.PLAYER))
                        & (tok_rel_seat >= 1)
                        & (tok_rel_seat <= 4)
                    )
                    H_tok_rs = H_tok_rs + torch.where(
                        (is_seat_all | is_player_cre).unsqueeze(-1), sc_tok, torch.zeros_like(sc_tok)
                    ) + torch.where(is_seat_all.unsqueeze(-1), sd_tok, torch.zeros_like(sd_tok))
                else:
                    H_tok_rs = H_tok_rs + torch.where(
                        is_seat_all.unsqueeze(-1), sc_tok + sd_tok, torch.zeros_like(sc_tok)
                    )

                # Enemy MP scale & debuff status (branchless over Nk & BT)
                pow_buf = torch.zeros((BT, 3), dtype=torch.float32, device=x.device)
                if Nk > 0 and self._pow_id_slot >= 0 and self._pow_amt_slot >= 0:
                    is_pow_k = (full_types[k0:v0] == int(Ent.POWER)) & (R[k0:v0, 0] < BT)
                    pk_dst = torch.where(is_pow_k, R[k0:v0, 0], torch.full_like(R[k0:v0, 0], BT))
                    pk_id = full_raw[k0:v0, self._pow_id_slot].long()
                    pk_amt = full_raw[k0:v0, self._pow_amt_slot].float().clamp_min(0.0) * is_pow_k.float()
                    pv_col = torch.where(pk_id == self._vuln_power_id, pk_amt, torch.zeros_like(pk_amt)) if self._vuln_power_id >= 0 else torch.zeros_like(pk_amt)
                    pw_col = torch.where(pk_id == self._weak_power_id, pk_amt, torch.zeros_like(pk_amt)) if self._weak_power_id >= 0 else torch.zeros_like(pk_amt)
                    pa_col = torch.where(pk_id == self._artifact_power_id, pk_amt, torch.zeros_like(pk_amt)) if self._artifact_power_id >= 0 else torch.zeros_like(pk_amt)
                    pow_buf = x.new_zeros((BT + 1, 3), dtype=torch.float32).index_add(
                        0, pk_dst, torch.stack([pv_col, pw_col, pa_col], dim=-1)
                    )[:BT]
                tok_vuln_amt, tok_weak_amt, tok_art_amt = pow_buf.unbind(-1)

                any_unvuln_enemy = torch.zeros(B, dtype=torch.bool, device=x.device)
                any_unweak_enemy = torch.zeros(B, dtype=torch.bool, device=x.device)
                sum_active_allies_atk = (play_atk * (ally_mask_4 & seat_can_act).float()).sum(dim=1)
                if self._cre_kind_slot >= 0:
                    is_enemy_mp = (
                        (full_types[:BT] == int(Ent.CREATURE))
                        & (full_raw[:BT, self._cre_kind_slot] == int(CreatureKind.ENEMY))
                        & (n_seats[tok_b] > 1)
                        & is_combat[tok_b]
                    )
                    e_hp = full_raw[:BT, self._cre_hp_slot].float().clamp_min(0.0) if self._cre_hp_slot >= 0 else torch.zeros(BT, dtype=torch.float32, device=x.device)
                    e_mhp = full_raw[:BT, self._cre_max_hp_slot].float().clamp_min(1.0) if self._cre_max_hp_slot >= 0 else torch.ones(BT, dtype=torch.float32, device=x.device)
                    e_alive = (full_raw[:BT, self._cre_alive_slot] > 0) if self._cre_alive_slot >= 0 else (e_hp > 0.0)
                    if self._cre_model_slot >= 0:
                        mon_lid = (full_raw[:BT, self._cre_model_slot].long() - self._enemy_model_off).clamp(
                            0, int(self._monster_solo_hp_a8.shape[0]) - 1
                        )
                        solo_hp = self._monster_solo_hp_a8[mon_lid].clamp_min(1.0)
                    else:
                        solo_hp = torch.full_like(e_mhp, 50.0)
                    p_alive = (
                        g_raw[tok_b, self._g_players_alive_slot].float().clamp_min(1.0)
                        if self._g_players_alive_slot >= 0
                        else n_seats[tok_b].float().clamp_min(1.0)
                    )
                    e_scale = (e_mhp / solo_hp).clamp(0.0, 6.0) / 4.0
                    e_hp_per_p = torch.log1p((e_hp / p_alive).clamp_min(0.0)).clamp(0.0, SYMLOG_CLIP) / float(SYMLOG_CLIP)
                    en_feats = torch.stack(
                        [
                            e_scale,
                            e_hp_per_p,
                            (tok_vuln_amt > 0.0).float(),
                            (tok_vuln_amt / 5.0).clamp(0.0, 1.0),
                            (tok_weak_amt > 0.0).float(),
                            (tok_weak_amt / 5.0).clamp(0.0, 1.0),
                            (tok_art_amt > 0.0).float(),
                            (sum_active_allies_atk[tok_b] / 10.0).clamp(0.0, 2.0),
                        ],
                        dim=-1,
                    ) * is_enemy_mp.unsqueeze(-1).float()
                    H_tok_rs = H_tok_rs + self.enemy_mp_scale_proj(
                        en_feats.to(self.enemy_mp_scale_proj.weight.dtype)
                    ).to(H_tok_rs.dtype)
                    any_unvuln_enemy = (is_enemy_mp & e_alive & (tok_vuln_amt <= 0.0)).view(B, T).any(dim=1)
                    any_unweak_enemy = (is_enemy_mp & e_alive & (tok_weak_amt <= 0.0)).view(B, T).any(dim=1)

                waiting_b4 = (
                    mp_extras.waiting_rel_seats.bool()
                    if mp_extras.waiting_rel_seats is not None
                    else torch.zeros((B, 4), dtype=torch.bool, device=x.device)
                )
                active_nw_ally = ally_mask_4 & seat_can_act & (~waiting_b4)
                ally_has_vuln = ((play_vuln > 0.0) & active_nw_ally).any(dim=1)
                ally_has_weak = ((play_weak > 0.0) & active_nw_ally).any(dim=1)
                ally_has_tbuf = ((play_tbuf > 0.0) & active_nw_ally).any(dim=1)
                self_has_atk = play_atk[:, 0] > 0.0
                wait_synergy_feats = torch.stack(
                    [
                        (ally_has_vuln & any_unvuln_enemy).float(),
                        (ally_has_weak & any_enemy_attacking & any_unweak_enemy).float(),
                        (self_has_atk & any_unvuln_enemy).float(),
                        ally_has_tbuf.float(),
                    ],
                    dim=-1,
                ) * in_cmb_mp_f.unsqueeze(-1)
            else:
                # --- A. Per-relative-seat [B, 4] state & incoming damage ---
                seat_alive = torch.zeros((B, 4), dtype=torch.bool, device=x.device)
                seat_can_act = torch.zeros((B, 4), dtype=torch.bool, device=x.device)
                seat_hp = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                seat_max_hp = torch.ones((B, 4), dtype=torch.float32, device=x.device)
                seat_block = torch.zeros((B, 4), dtype=torch.float32, device=x.device)

                is_seat_all = (full_types[:BT] == int(Ent.SEAT)) & (tok_rel_seat >= 1) & (tok_rel_seat <= 4)
                seat_tok_idx = torch.nonzero(is_seat_all, as_tuple=False).squeeze(-1)
                if seat_tok_idx.numel() > 0:
                    sb = seat_tok_idx // T
                    sr = (tok_rel_seat[seat_tok_idx] - 1).clamp(0, 3)
                    al_v = (full_raw[seat_tok_idx, self._seat_alive_slot] > 0) if self._seat_alive_slot >= 0 else torch.ones_like(sb, dtype=torch.bool)
                    rd_v = (full_raw[seat_tok_idx, self._seat_ready_slot] != 0) if self._seat_ready_slot >= 0 else torch.zeros_like(sb, dtype=torch.bool)
                    seat_alive[sb, sr] = al_v
                    seat_can_act[sb, sr] = al_v & (~rd_v) & is_combat[sb]
                    if self._seat_hp_slot >= 0:
                        seat_hp[sb, sr] = full_raw[seat_tok_idx, self._seat_hp_slot].float().clamp_min(0.0)
                    if self._seat_max_hp_slot >= 0:
                        seat_max_hp[sb, sr] = full_raw[seat_tok_idx, self._seat_max_hp_slot].float().clamp_min(1.0)
                    if self._seat_block_slot >= 0:
                        seat_block[sb, sr] = full_raw[seat_tok_idx, self._seat_block_slot].float().clamp_min(0.0)

                # Sum incoming damage from enemy INTENTS rotated to relative seat r0 in {0..3}
                seat_inc_dmg = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                any_enemy_attacking = torch.zeros(B, dtype=torch.bool, device=x.device)
                if Nk > 0:
                    is_int_k = full_types[k0:v0] == int(Ent.INTENT)
                    if bool(is_int_k.any()):
                        ik_idx = torch.nonzero(is_int_k, as_tuple=False).squeeze(-1)
                        ik_owner = R[k0 + ik_idx, 0]
                        ik_b = torch.where(ik_owner < BT, ik_owner // T, torch.zeros_like(ik_owner))
                        ik_raw = full_raw[k0 + ik_idx]
                        ik_hits = ik_raw[:, self._intent_hits_slot].float().clamp_min(1.0)
                        ik_dmgs = ik_raw[:, self._intent_dmg_slots].float()  # [Mi, 4] indexed by abs seat
                        ik_valid_ns = n_seats[ik_b].clamp_min(1)
                        ik_act_s = acting_seat[ik_b]
                        k_offs = torch.arange(4, device=x.device).unsqueeze(0)  # [1, 4]
                        abs_k = torch.remainder(ik_act_s.unsqueeze(1) + k_offs, ik_valid_ns.unsqueeze(1))
                        rel_d = ik_dmgs.gather(1, abs_k).clamp_min(0.0) * ik_hits.unsqueeze(1)  # [Mi, 4]
                        valid_k = (k_offs < ik_valid_ns.unsqueeze(1)) & (n_seats[ik_b] > 1).unsqueeze(1)
                        rel_d = rel_d * valid_k.float()
                        seat_inc_dmg.index_add_(0, ik_b, rel_d)
                        has_atk_i = (rel_d.sum(dim=1) > 0.0)
                        if bool(has_atk_i.any()):
                            any_enemy_attacking[ik_b[has_atk_i]] = True

                net_unblocked = (seat_inc_dmg - seat_block).clamp_min(0.0)  # [B, 4]

                # --- B. Per-relative-seat [B, 4] playable hand counts & deck profile counts ---
                play_vuln = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                play_weak = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                play_odeb = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                play_atk = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                play_tbuf = torch.zeros((B, 4), dtype=torch.float32, device=x.device)

                deck_tot = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                deck_atk = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                deck_vuln = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                deck_weak = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                deck_odeb = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                deck_tbuf = torch.zeros((B, 4), dtype=torch.float32, device=x.device)
                deck_zma = torch.zeros((B, 4), dtype=torch.float32, device=x.device)

                if self._card_zone_slot >= 0 and self._card_id_slot >= 0:
                    is_card_tok = (full_types[:BT] == int(Ent.CARD)) & (tok_rel_seat >= 1) & (tok_rel_seat <= 4)
                    c_idx = torch.nonzero(is_card_tok, as_tuple=False).squeeze(-1)
                    if c_idx.numel() > 0:
                        cb = c_idx // T
                        cr = (tok_rel_seat[c_idx] - 1).clamp(0, 3)
                        c_mp = (n_seats[cb] > 1)
                        if bool(c_mp.any()):
                            c_idx = c_idx[c_mp]
                            cb = cb[c_mp]
                            cr = cr[c_mp]
                            czone = full_raw[c_idx, self._card_zone_slot].long()
                            cid = full_raw[c_idx, self._card_id_slot].long().clamp(0, card_n_lim)
                            ccnt = (
                                full_raw[c_idx, self._card_count_slot].float().clamp_min(1.0)
                                if self._card_count_slot >= 0
                                else torch.ones_like(cb, dtype=torch.float32)
                            )
                            cflags = (
                                full_raw[c_idx, self._card_hand_flags_slot].long()
                                if self._card_hand_flags_slot >= 0
                                else torch.zeros_like(cb)
                            )
                            c_is_v = self._card_is_vuln[cid].float()
                            c_is_w = self._card_is_weak[cid].float()
                            c_is_od = self._card_is_other_debuff[cid].float()
                            c_is_a = self._card_is_attack[cid].float()
                            c_is_zma = self._card_is_zma[cid].float()
                            c_is_tb = self._card_is_team_buff[cid].float()

                            # Playable hand cards (in combat, Zone.HAND, HandFlag.CAN_PLAY bit 0)
                            is_play_h = (czone == int(Zone.HAND)) & ((cflags & int(HandFlag.CAN_PLAY)) != 0) & is_combat[cb]
                            if bool(is_play_h.any()):
                                ph_flat = cb[is_play_h] * 4 + cr[is_play_h]
                                play_vuln.view(-1).index_add_(0, ph_flat, c_is_v[is_play_h])
                                play_weak.view(-1).index_add_(0, ph_flat, c_is_w[is_play_h])
                                play_odeb.view(-1).index_add_(0, ph_flat, c_is_od[is_play_h])
                                play_atk.view(-1).index_add_(0, ph_flat, c_is_a[is_play_h])
                                play_tbuf.view(-1).index_add_(0, ph_flat, c_is_tb[is_play_h])

                            # Deck profile: OOC -> Zone.DECK; in-combat -> HAND | DRAW | DISCARD | EXHAUST
                            in_cmb_c = is_combat[cb]
                            is_deck_ooc = (~in_cmb_c) & (czone == int(Zone.DECK))
                            is_deck_cmb = in_cmb_c & (
                                (czone == int(Zone.HAND))
                                | (czone == int(Zone.DRAW))
                                | (czone == int(Zone.DISCARD))
                                | (czone == int(Zone.EXHAUST))
                            )
                            is_dk = is_deck_ooc | is_deck_cmb
                            if bool(is_dk.any()):
                                dk_flat = cb[is_dk] * 4 + cr[is_dk]
                                w_cnt = ccnt[is_dk]
                                deck_tot.view(-1).index_add_(0, dk_flat, w_cnt)
                                deck_atk.view(-1).index_add_(0, dk_flat, w_cnt * c_is_a[is_dk])
                                deck_vuln.view(-1).index_add_(0, dk_flat, w_cnt * c_is_v[is_dk])
                                deck_weak.view(-1).index_add_(0, dk_flat, w_cnt * c_is_w[is_dk])
                                deck_odeb.view(-1).index_add_(0, dk_flat, w_cnt * c_is_od[is_dk])
                                deck_tbuf.view(-1).index_add_(0, dk_flat, w_cnt * c_is_tb[is_dk])
                                deck_zma.view(-1).index_add_(0, dk_flat, w_cnt * c_is_zma[is_dk])

                # --- C. Build ally_combat_summary [B, 4, 10] & inject on Ent.SEAT + PLAYER Ent.CREATURE ---
                ally_mask_4 = torch.tensor([False, True, True, True], device=x.device).unsqueeze(0)  # [1, 4]
                ally_inc = torch.where(ally_mask_4 & seat_alive, net_unblocked, torch.full_like(net_unblocked, -1.0))
                max_ally_inc = ally_inc.max(dim=1, keepdim=True).values
                is_most_threatened = (ally_mask_4 & seat_alive & (max_ally_inc > 0.0) & (net_unblocked >= max_ally_inc - 1e-4)).float()

                ally_act_atk = torch.where(ally_mask_4 & seat_can_act, play_atk, torch.full_like(play_atk, -1.0))
                max_ally_atk = ally_act_atk.max(dim=1, keepdim=True).values
                is_highest_atk_ally = (ally_mask_4 & seat_can_act & (max_ally_atk > 0.0) & (play_atk >= max_ally_atk - 1e-4)).float()

                seat_combat_feats = torch.stack(
                    [
                        seat_can_act.float(),
                        (play_vuln / 3.0).clamp(0.0, 2.0),
                        (play_weak / 3.0).clamp(0.0, 2.0),
                        (play_odeb / 3.0).clamp(0.0, 2.0),
                        (play_atk / 5.0).clamp(0.0, 2.0),
                        (play_tbuf / 3.0).clamp(0.0, 2.0),
                        (net_unblocked / seat_max_hp).clamp(0.0, 2.0),
                        (seat_alive & (net_unblocked >= seat_hp) & (net_unblocked > 0.0)).float(),
                        is_most_threatened,
                        is_highest_atk_ally,
                    ],
                    dim=-1,
                ) * in_cmb_mp_f.view(B, 1, 1)  # [B, 4, 10]

                # Build seat_deck_profile [B, 4, 6] (OOC + in-combat, strictly 0 for 1-seat)
                dk_denom = deck_tot.clamp_min(1.0)
                seat_deck_feats = torch.stack(
                    [
                        (deck_atk / dk_denom).clamp(0.0, 1.0),
                        (deck_vuln / 5.0).clamp(0.0, 2.0),
                        (deck_weak / 5.0).clamp(0.0, 2.0),
                        (deck_odeb / 5.0).clamp(0.0, 2.0),
                        (deck_tbuf / 5.0).clamp(0.0, 2.0),
                        (deck_zma / dk_denom).clamp(0.0, 1.0),
                    ],
                    dim=-1,
                ) * mp_b_f.view(B, 1, 1)  # [B, 4, 6]

                if seat_tok_idx.numel() > 0:
                    sb = seat_tok_idx // T
                    sr = (tok_rel_seat[seat_tok_idx] - 1).clamp(0, 3)
                    sc_delta = self.ally_combat_summary_proj(
                        seat_combat_feats[sb, sr].to(self.ally_combat_summary_proj.weight.dtype)
                    ).to(H_tok_rs.dtype)
                    sd_delta = self.seat_deck_profile_proj(
                        seat_deck_feats[sb, sr].to(self.seat_deck_profile_proj.weight.dtype)
                    ).to(H_tok_rs.dtype)
                    H_tok_rs = H_tok_rs.index_add(0, seat_tok_idx, sc_delta + sd_delta)

                # Also inject ally_combat_summary on PLAYER Ent.CREATURE tokens
                if self._cre_kind_slot >= 0:
                    is_player_cre = (
                        (full_types[:BT] == int(Ent.CREATURE))
                        & (full_raw[:BT, self._cre_kind_slot] == int(CreatureKind.PLAYER))
                        & (tok_rel_seat >= 1)
                        & (tok_rel_seat <= 4)
                    )
                    pc_idx = torch.nonzero(is_player_cre, as_tuple=False).squeeze(-1)
                    if pc_idx.numel() > 0:
                        pb = pc_idx // T
                        pr = (tok_rel_seat[pc_idx] - 1).clamp(0, 3)
                        pc_delta = self.ally_combat_summary_proj(
                            seat_combat_feats[pb, pr].to(self.ally_combat_summary_proj.weight.dtype)
                        ).to(H_tok_rs.dtype)
                        H_tok_rs = H_tok_rs.index_add(0, pc_idx, pc_delta)

                # --- D. Enemy MP scale & debuff status [M_en, 8] + wait_synergy_feats [B, 4] ---
                tok_vuln_amt = torch.zeros(BT, dtype=torch.float32, device=x.device)
                tok_weak_amt = torch.zeros(BT, dtype=torch.float32, device=x.device)
                tok_art_amt = torch.zeros(BT, dtype=torch.float32, device=x.device)
                if Nk > 0 and self._pow_id_slot >= 0 and self._pow_amt_slot >= 0:
                    is_pow_k = (full_types[k0:v0] == int(Ent.POWER)) & (R[k0:v0, 0] < BT)
                    pk_idx = torch.nonzero(is_pow_k, as_tuple=False).squeeze(-1)
                    if pk_idx.numel() > 0:
                        pk_own = R[k0 + pk_idx, 0]
                        pk_id = full_raw[k0 + pk_idx, self._pow_id_slot].long()
                        pk_amt = full_raw[k0 + pk_idx, self._pow_amt_slot].float().clamp_min(0.0)
                        if self._vuln_power_id >= 0:
                            tok_vuln_amt.index_add_(0, pk_own, torch.where(pk_id == self._vuln_power_id, pk_amt, torch.zeros_like(pk_amt)))
                        if self._weak_power_id >= 0:
                            tok_weak_amt.index_add_(0, pk_own, torch.where(pk_id == self._weak_power_id, pk_amt, torch.zeros_like(pk_amt)))
                        if self._artifact_power_id >= 0:
                            tok_art_amt.index_add_(0, pk_own, torch.where(pk_id == self._artifact_power_id, pk_amt, torch.zeros_like(pk_amt)))

                any_unvuln_enemy = torch.zeros(B, dtype=torch.bool, device=x.device)
                any_unweak_enemy = torch.zeros(B, dtype=torch.bool, device=x.device)
                sum_active_allies_atk = (play_atk * (ally_mask_4 & seat_can_act).float()).sum(dim=1)  # [B]

                if self._cre_kind_slot >= 0:
                    is_enemy_cre = (full_types[:BT] == int(Ent.CREATURE)) & (
                        full_raw[:BT, self._cre_kind_slot] == int(CreatureKind.ENEMY)
                    )
                    en_idx = torch.nonzero(is_enemy_cre, as_tuple=False).squeeze(-1)
                    if en_idx.numel() > 0:
                        eb = en_idx // T
                        e_mp = (n_seats[eb] > 1) & is_combat[eb]
                        if bool(e_mp.any()):
                            en_idx = en_idx[e_mp]
                            eb = eb[e_mp]
                            e_hp = full_raw[en_idx, self._cre_hp_slot].float().clamp_min(0.0) if self._cre_hp_slot >= 0 else torch.zeros_like(eb, dtype=torch.float32)
                            e_mhp = full_raw[en_idx, self._cre_max_hp_slot].float().clamp_min(1.0) if self._cre_max_hp_slot >= 0 else torch.ones_like(eb, dtype=torch.float32)
                            e_alive = (full_raw[en_idx, self._cre_alive_slot] > 0) if self._cre_alive_slot >= 0 else (e_hp > 0.0)
                            if self._cre_model_slot >= 0:
                                mon_lid = (full_raw[en_idx, self._cre_model_slot].long() - self._enemy_model_off).clamp(
                                    0, int(self._monster_solo_hp_a8.shape[0]) - 1
                                )
                                solo_hp = self._monster_solo_hp_a8[mon_lid].clamp_min(1.0)
                            else:
                                solo_hp = torch.full_like(e_mhp, 50.0)
                            p_alive = (
                                g_raw[eb, self._g_players_alive_slot].float().clamp_min(1.0)
                                if self._g_players_alive_slot >= 0
                                else n_seats[eb].float().clamp_min(1.0)
                            )
                            e_scale = (e_mhp / solo_hp).clamp(0.0, 6.0) / 4.0
                            e_hp_per_p = torch.log1p((e_hp / p_alive).clamp_min(0.0)).clamp(0.0, SYMLOG_CLIP) / float(SYMLOG_CLIP)
                            ev_amt = tok_vuln_amt[en_idx]
                            ew_amt = tok_weak_amt[en_idx]
                            ea_amt = tok_art_amt[en_idx]
                            en_feats = torch.stack(
                                [
                                    e_scale,
                                    e_hp_per_p,
                                    (ev_amt > 0.0).float(),
                                    (ev_amt / 5.0).clamp(0.0, 1.0),
                                    (ew_amt > 0.0).float(),
                                    (ew_amt / 5.0).clamp(0.0, 1.0),
                                    (ea_amt > 0.0).float(),
                                    (sum_active_allies_atk[eb] / 10.0).clamp(0.0, 2.0),
                                ],
                                dim=-1,
                            )
                            en_delta = self.enemy_mp_scale_proj(
                                en_feats.to(self.enemy_mp_scale_proj.weight.dtype)
                            ).to(H_tok_rs.dtype)
                            H_tok_rs = H_tok_rs.index_add(0, en_idx, en_delta)

                            unv_e = e_alive & (ev_amt <= 0.0)
                            unw_e = e_alive & (ew_amt <= 0.0)
                            if bool(unv_e.any()):
                                any_unvuln_enemy[eb[unv_e]] = True
                            if bool(unw_e.any()):
                                any_unweak_enemy[eb[unw_e]] = True

                # Build 4-dim wait_synergy_feats [B, 4] (active non-waiting allies vs self hand)
                waiting_b4 = (
                    mp_extras.waiting_rel_seats.bool()
                    if mp_extras.waiting_rel_seats is not None
                    else torch.zeros((B, 4), dtype=torch.bool, device=x.device)
                )
                active_nw_ally = ally_mask_4 & seat_can_act & (~waiting_b4)  # [B, 4]
                ally_has_vuln = ((play_vuln > 0.0) & active_nw_ally).any(dim=1)
                ally_has_weak = ((play_weak > 0.0) & active_nw_ally).any(dim=1)
                ally_has_tbuf = ((play_tbuf > 0.0) & active_nw_ally).any(dim=1)
                self_has_atk = play_atk[:, 0] > 0.0
                wait_synergy_feats = torch.stack(
                    [
                        (ally_has_vuln & any_unvuln_enemy).float(),
                        (ally_has_weak & any_enemy_attacking & any_unweak_enemy).float(),
                        (self_has_atk & any_unvuln_enemy).float(),
                        ally_has_tbuf.float(),
                    ],
                    dim=-1,
                ) * in_cmb_mp_f.unsqueeze(-1)

        if self.mp_cfg.use_rel_intent_dmg and Nk > 0:
            kid_owner = R[k0:v0, 0]
            kid_b = torch.where(kid_owner < BT, kid_owner // T, torch.zeros_like(kid_owner))
            kid_rel_dmg = self._compute_rel_intent_delta(
                full_types[k0:v0], full_raw[k0:v0], kid_b, acting_seat, n_seats, H.dtype, sync_free=sync_free
            )
            H_kid_rs = H[k0:v0] + kid_rel_dmg
        else:
            H_kid_rs = H[k0:v0]

        H = torch.cat([H_tok_rs, H_kid_rs, H[v0:a0], H_act_rs, H[N : N + 1]], dim=0)

        # Identify acting seat's SEATS token index per batch element (for WAIT token conditioning)
        is_self_seat_tok = (full_types[:BT] == int(Ent.SEAT)) & (tok_rel_seat == REL_SEAT_SELF)
        if sync_free:
            t_pos = torch.arange(T, dtype=torch.long, device=x.device).unsqueeze(0).expand(B, T)
            self_seat_tok_idx = torch.where(is_self_seat_tok.view(B, T), t_pos, torch.zeros_like(t_pos)).amax(dim=1)
        else:
            self_seat_tok_idx = torch.zeros(B, dtype=torch.long, device=x.device)  # fallback: token 0 (GLOBAL)
            if bool(is_self_seat_tok.any()):
                ss_pos = torch.nonzero(is_self_seat_tok, as_tuple=False).squeeze(-1)
                self_seat_tok_idx[ss_pos // T] = ss_pos % T

        # Extract per-action verb/tgt -> E2E action kind IDs [B, A]
        a_raw = full_raw[a0:N]
        a_verb = a_raw[:, base._a_verb].view(B, A)
        a_has_tgt = (a_raw[:, base._a_tgt] >= 0).view(B, A)
        act_kind = map_spire_action_to_e2e_kind(
            a_verb, a_has_tgt, g_kind[:, None].expand(B, A), g_kind_sub[:, None].expand(B, A), is_combat[:, None].expand(B, A)
        )

        # Relations: owner + related-entity links
        Ne = edges.shape[0]
        idx = torch.cat([R[:BT, 0], R[:BT, 1], R[k0:v0, 1], edges[:, 1]])
        g_own, g_rel = _take(H, idx, idx < N).split([BT, BT + Nk + Ne])
        l_tok, l_kid, l_edge = base.link_rel(g_rel).split([BT, Nk, Ne])
        tok = H[:BT] + base.link_own(g_own) + l_tok
        kid = H[k0:v0] + l_kid
        edge = base.type_emb(edges[:, 2] + int(Ent.EDGE_OUT)) + l_edge

        # Pooling stage 1: VARS -> tokens / kids / actions
        dev_p = tok.device
        p_sink = 256 if dev_p.type == "cuda" else 1
        var_idx = R[v0:a0, 0]
        var_sink = N + (torch.arange(Nv, device=dev_p) & (p_sink - 1))
        var_dst = torch.where(var_idx < N, var_idx, var_sink)
        var_delta = tok.new_zeros(N + p_sink, d).index_add(0, var_dst, base.phi_var(H[v0:a0]).to(tok.dtype))
        P_v0 = torch.cat([tok, kid], dim=0) + var_delta[:v0]
        P_act = H[a0:N] + var_delta[a0:N]

        # Audit §4.1 (#4b & #4c): action target self/ally role embedding + dedicated MEND target features on P_act!
        if (self.mp_cfg.use_act_tgt_role or self.mp_cfg.use_mend_features) and (
            (sync_free and has_mp_cpu is not False) or ((not sync_free) and bool((n_seats > 1).any()))
        ):
            ra_tgt = R[a0:N, 1]  # [B*A] target token index in [0..BT-1] or N
            has_tgt_tok = (ra_tgt < BT) & (n_seats[act_b] > 1)
            safe_tgt = torch.where(has_tgt_tok, ra_tgt, torch.zeros_like(ra_tgt))
            tgt_type = torch.where(has_tgt_tok, full_types[safe_tgt], torch.zeros_like(ra_tgt))
            tgt_rel = torch.where(has_tgt_tok, tok_rel_seat[safe_tgt], torch.zeros_like(ra_tgt))

            if self.mp_cfg.use_act_tgt_role:
                role_cls = torch.zeros(B * A, dtype=torch.long, device=x.device)
                is_cre_tgt = has_tgt_tok & (tgt_type == int(Ent.CREATURE))
                if self._cre_kind_slot >= 0:
                    ckind = full_raw[safe_tgt, self._cre_kind_slot].long()
                    is_player = ckind == int(CreatureKind.PLAYER)
                    is_pet = ckind == int(CreatureKind.PET)
                    role_cls = torch.where(
                        is_cre_tgt & (is_player | is_pet) & (tgt_rel == REL_SEAT_SELF),
                        torch.full_like(role_cls, 1),
                        role_cls,
                    )
                    role_cls = torch.where(
                        is_cre_tgt & is_player & (tgt_rel >= 2),
                        torch.full_like(role_cls, 2),
                        role_cls,
                    )
                    role_cls = torch.where(
                        is_cre_tgt & is_pet & (tgt_rel >= 2),
                        torch.full_like(role_cls, 3),
                        role_cls,
                    )
                is_seat_tgt = has_tgt_tok & (tgt_type == int(Ent.SEAT))
                role_cls = torch.where(
                    is_seat_tgt & (tgt_rel == REL_SEAT_SELF),
                    torch.full_like(role_cls, 1),
                    role_cls,
                )
                role_cls = torch.where(
                    is_seat_tgt & (tgt_rel >= 2),
                    torch.full_like(role_cls, 2),
                    role_cls,
                )
                role_emb = self.act_tgt_role_emb(role_cls).to(P_act.dtype)
                P_act = P_act + torch.where((role_cls > 0).unsqueeze(-1), role_emb, torch.zeros_like(role_emb))

            if self.mp_cfg.use_mend_features and self._seat_hp_slot >= 0 and self._seat_max_hp_slot >= 0:
                is_mend_act = (
                    has_tgt_tok
                    & (a_raw[:, base._a_verb] == int(Verb.CHOOSE_OPTION))
                    & (tgt_type == int(Ent.SEAT))
                    & (tgt_rel >= 2)
                )
                if sync_free:
                    m_hp = full_raw[safe_tgt, self._seat_hp_slot].float().clamp_min(0.0)
                    m_mhp = full_raw[safe_tgt, self._seat_max_hp_slot].float().clamp_min(1.0)
                    hp_ratio = (m_hp / m_mhp).clamp(0.0, 1.0)
                    missing_ratio = ((m_mhp - m_hp) / m_mhp).clamp(0.0, 1.0)
                    eff_heal_ratio = (torch.minimum(0.3 * m_mhp, (m_mhp - m_hp).clamp_min(0.0)) / m_mhp).clamp(0.0, 1.0)
                    is_lowest = (hp_ratio <= ally_min_hp_ratio[act_b] + 1e-4).float()
                    mend_feats = torch.stack([hp_ratio, missing_ratio, eff_heal_ratio, is_lowest], dim=-1)
                    mend_delta = (
                        self.mend_act_emb.to(P_act.dtype).unsqueeze(0)
                        + self.mend_tgt_proj(mend_feats.to(self.mend_tgt_proj.weight.dtype)).to(P_act.dtype)
                    )
                    P_act = P_act + torch.where(is_mend_act.unsqueeze(-1), mend_delta, torch.zeros_like(mend_delta))
                elif bool(is_mend_act.any()):
                    m_idx = torch.nonzero(is_mend_act, as_tuple=False).squeeze(-1)
                    m_tgt = safe_tgt[m_idx]
                    m_b = act_b[m_idx]
                    m_hp = full_raw[m_tgt, self._seat_hp_slot].float().clamp_min(0.0)
                    m_mhp = full_raw[m_tgt, self._seat_max_hp_slot].float().clamp_min(1.0)
                    hp_ratio = (m_hp / m_mhp).clamp(0.0, 1.0)
                    missing_ratio = ((m_mhp - m_hp) / m_mhp).clamp(0.0, 1.0)
                    eff_heal_ratio = (torch.minimum(0.3 * m_mhp, (m_mhp - m_hp).clamp_min(0.0)) / m_mhp).clamp(0.0, 1.0)
                    is_lowest = (hp_ratio <= ally_min_hp_ratio[m_b] + 1e-4).float()
                    mend_feats = torch.stack([hp_ratio, missing_ratio, eff_heal_ratio, is_lowest], dim=-1)  # [M, 4]
                    mend_delta = (
                        self.mend_act_emb.to(P_act.dtype).unsqueeze(0)
                        + self.mend_tgt_proj(mend_feats.to(self.mend_tgt_proj.weight.dtype)).to(P_act.dtype)
                    )
                    P_act = P_act.index_add(0, m_idx, mend_delta)

        tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
        tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
        if base.structured_obs is not None:
            P_v0 = base.structured_obs.apply_struct_refs_v0(
                P_v0, kid_type_only, kid_raw, R[k0:v0, 0], R[:, 0], table, T, BT, v0, N
            )
        if base.public_inputs_v2 is not None:
            P_v0 = base.public_inputs_v2.apply_pre_kid_v0(
                P_v0, kid_type_only, kid_raw, R[k0:v0, 0], R[:, 0], table, T, BT, v0, N
            )

        # Pooling stage 2: non-promoted kids + map edges -> tokens
        pooled = base.phi_kid(torch.cat([P_v0[k0:v0], edge.to(P_v0.dtype)], dim=0))
        kid_type = torch.cat([kid_type_only, types.new_zeros(Ne)])

        if base.forecast_gate is not None:
            pooled = torch.where(
                (kid_type == int(Ent.FORECAST)).unsqueeze(-1),
                base.forecast_gate.to(pooled.dtype) * pooled,
                pooled,
            )
        if base.calc_gate is not None:
            for ci, ce in enumerate(CALC_ENTS):
                pooled = torch.where(
                    (kid_type == int(ce)).unsqueeze(-1),
                    base.calc_gate[ci].to(pooled.dtype) * pooled,
                    pooled,
                )
        if base.ahead_gate is not None:
            pooled = torch.where(
                (kid_type == int(Ent.AHEAD)).unsqueeze(-1),
                base.ahead_gate.to(pooled.dtype) * pooled,
                pooled,
            )
        # Also mask non-modeled extension kids (types >= 25) out of phi_kid pooling even if
        # both structured_obs and public_inputs_v2 are disabled.
        pooled = torch.where((kid_type >= int(Ent.STRUCT_REF)).unsqueeze(-1), pooled.new_zeros(()), pooled)
        if base.cfg.promote_powers:
            pooled = torch.where((kid_type == int(Ent.POWER)).unsqueeze(-1), pooled.new_zeros(()), pooled)

        ke_idx = torch.cat([R[k0:v0, 0], edges[:, 0]])
        ke_sink = BT + (torch.arange(Nk + Ne, device=dev_p) & (p_sink - 1))
        ke_dst = torch.where(ke_idx < BT, ke_idx, ke_sink)
        P_tok = P_v0[:BT] + P_v0.new_zeros(BT + p_sink, d).index_add(0, ke_dst, pooled.to(P_v0.dtype))[:BT]

        if base.structured_obs is not None:
            P_tok = base.structured_obs.apply_forecast_grouping_tok(
                P_tok, kid_type_only, kid_raw, R[k0:v0, 0], table, BT, N
            )
            P_tok = base.structured_obs.apply_aoe_var_binding_tok(
                P_tok, H[v0:a0], R[v0:a0, 0], R[v0:a0, 1], BT, N
            )
        if base.public_inputs_v2 is not None:
            P_tok = base.public_inputs_v2.apply_post_kid_tok(
                P_tok, types, raw, dest, kid_type_only, kid_raw, R[k0:v0, 0], table, T, BT, B, N,
                tok_types=tok_types, tok_raw=tok_raw,
            )

        if mech_pre_delta is not None:
            P_tok = P_tok.index_add(0, g_idx, mech_pre_delta.to(P_tok.dtype))

        # Inject communication switch embedding on GLOBAL token (zero-init!)
        if self.mp_cfg.use_comm:
            comm_delta = self.comm_flag_emb(mp_extras.comm_mode.long().clamp(0, 2)).to(P_tok.dtype)
            P_tok = P_tok.index_add(0, g_idx, comm_delta)

        if skip_power_pad:
            # Direct packed-assembly handoff for `forward_mp_student_packed` with `MpPackedMeta`
            # (skips dense `[B, T, D]` in_norm + dense `[B, P_max, D]` power scatter + `counts.max().item()` sync!)
            return {
                "P_tok": P_tok,
                "P_v0": P_v0,
                "k0": k0,
                "tok_rel_seat": tok_rel_seat,
                "table": table,
                "T": T,
                "P_max": 0,
                "P_act": P_act,
                "R": R,
                "a0": a0,
                "N": N,
                "is_combat": is_combat,
                "act_kind": act_kind,
                "post_global": mech_post_delta,
                "self_seat_tok_idx": self_seat_tok_idx,
                "n_active_allies": n_active_allies,
                "wait_synergy_feats": wait_synergy_feats,
            }

        h_tok = base.in_norm(P_tok).view(B, T, d)

        # Independent Power Token promotion -> [B, T + P_max, D]
        seq_parts = [h_tok]
        mask_parts = [tok_mask]
        P_max = 0
        if base.cfg.promote_powers and base.power_owner_proj is not None:
            is_pow_kid = (kid_type_only == int(Ent.POWER)) & (R[k0:v0, 0] < BT)
            pow_idx = torch.nonzero(is_pow_kid, as_tuple=False).squeeze(-1)
            if pow_idx.numel() > 0:
                pow_owner = R[k0 + pow_idx, 0]
                pow_b = pow_owner // T
                order = torch.argsort(pow_b, stable=True)
                pow_idx = pow_idx[order]
                pow_owner = pow_owner[order]
                pow_b = pow_b[order]
                counts = torch.bincount(pow_b, minlength=B)
                P_max = int(counts.max().item())
                starts = torch.cumsum(counts, dim=0) - counts
                slots = torch.arange(pow_idx.numel(), device=dev_p) - starts[pow_b]
                pow_vec = P_v0[k0 + pow_idx] + base.power_owner_proj(P_tok[pow_owner])
                if self.mp_cfg.use_rel_seat:
                    pow_vec = pow_vec + self.rel_seat_emb(tok_rel_seat[pow_owner]).to(pow_vec.dtype)
                pow_vec = base.in_norm(pow_vec).to(h_tok.dtype)
                h_pow = h_tok.new_zeros(B, P_max, d)
                h_pow[pow_b, slots] = pow_vec
                pow_mask = torch.zeros(B, P_max, dtype=torch.bool, device=dev_p)
                pow_mask[pow_b, slots] = True
                seq_parts.append(h_pow)
                mask_parts.append(pow_mask)

        # Append teammate comm tokens (private options + top-k intents) when present
        if self.mp_cfg.use_comm:
            comm_x, comm_m = self._encode_comm_tokens(mp_extras, table, h_tok.dtype)
            if comm_x is not None and comm_m is not None:
                seq_parts.append(comm_x)
                mask_parts.append(comm_m)

        x_tr = torch.cat(seq_parts, dim=1) if len(seq_parts) > 1 else seq_parts[0]
        tr_mask = torch.cat(mask_parts, dim=1) if len(mask_parts) > 1 else mask_parts[0]

        return {
            "x_tr": x_tr,
            "tr_mask": tr_mask,
            "T": T,
            "P_max": P_max,
            "P_act": P_act,
            "R": R,
            "a0": a0,
            "N": N,
            "is_combat": is_combat,
            "act_kind": act_kind,
            "post_global": mech_post_delta,
            "self_seat_tok_idx": self_seat_tok_idx,
            "n_active_allies": n_active_allies,
            "wait_synergy_feats": wait_synergy_feats,
        }

    def _run_block_with_seat_film(self, blk: nn.Module, film: nn.Linear, x: Tensor, keep: Tensor, seat_oh: Tensor) -> Tensor:
        """Run `ppo.e2e.net.Block` with zero-init FiLM modulation `(1 + s) * RMSNorm(x) + b`."""
        b, t, d = x.shape
        s1, b1, s2, b2 = film(seat_oh.to(film.weight.dtype)).to(x.dtype).unsqueeze(1).chunk(4, dim=-1)
        h1 = blk.n1(x)
        h1 = h1 + h1 * s1 + b1
        q, k, v = blk.qkv(h1).view(b, t, 3, blk.heads, d // blk.heads).unbind(2)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=keep
        )
        x = x + blk.out(a.transpose(1, 2).reshape(b, t, d))
        h2 = blk.n2(x)
        h2 = h2 + h2 * s2 + b2
        return x + blk.w2(F.silu(blk.w1(h2)) * blk.v(h2))

    def _run_trunk_and_heads_mp(
        self,
        enc: dict[str, Any],
        act_mask: Tensor,
        mp_extras: MultiSeatExtras,
        *,
        compute_value: bool,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        base = self.base
        x_tr: Tensor = enc["x_tr"]
        tr_mask: Tensor = enc["tr_mask"]
        B, _T_tr, d = x_tr.shape
        T: int = enc["T"]
        A = act_mask.shape[1]
        BT = B * T
        keep = tr_mask[:, None, None, :]

        # Seat-count 3-dim indicator [n==2, n==3, n==4] (all zeros for n==1)
        ns = mp_extras.n_seats.long()
        seat_oh = torch.stack([(ns == 2), (ns == 3), (ns == 4)], dim=-1).float()
        if mp_extras.has_mp is not None:
            use_film = self.mp_cfg.use_seat_count_film and bool(mp_extras.has_mp)
        else:
            use_film = self.mp_cfg.use_seat_count_film and bool((ns > 1).any())

        x, keep, seat_oh = base.to_trunk_device(x_tr, keep, seat_oh)
        for l_idx, blk in enumerate(base.blocks):
            if use_film:
                x = self._run_block_with_seat_film(blk, self.seat_film[l_idx], x, keep, seat_oh)
            else:
                x = blk(x, keep)
        x = x.to(x_tr.device)
        h_tr = base.norm(x)

        post_global: Tensor | None = enc["post_global"]
        h_tok_out = h_tr[:, :T]
        if post_global is not None:
            g_idx = torch.arange(B, device=h_tr.device) * T
            h_tok_out = h_tok_out.reshape(BT, d).index_add(0, g_idx, post_global.to(h_tr.dtype)).view(B, T, d)

        # Action option representations
        R: Tensor = enc["R"]
        a0: int = enc["a0"]
        N: int = enc["N"]
        P_act: Tensor = enc["P_act"]
        ra = R[a0:N].reshape(-1)
        refs = _take(h_tok_out.reshape(BT, d), ra, ra < BT).view(B * A, 3 * d)
        h_opt = base.act_norm(P_act.to(h_tok_out.dtype) + base.act_refs(refs)).view(B, A, d)
        h_state = h_tok_out[:, 0]
        e_kind = base.kind(enc["act_kind"])

        if base.cfg.fp32_heads:
            with torch.autocast(h_opt.device.type, enabled=False):
                zc = base.head_combat(h_opt.float(), h_state.float(), e_kind.float())
                zo = base.head_ooc(h_opt.float(), h_state.float(), e_kind.float())
        else:
            zc = base.head_combat(h_opt, h_state, e_kind)
            zo = base.head_ooc(h_opt, h_state, e_kind)

        eff_act_mask = act_mask if mp_extras.seat_action_mask is None else (act_mask & mp_extras.seat_action_mask)
        is_combat: Tensor = enc["is_combat"]
        logits = torch.where(is_combat[:, None], zc, zo).float().masked_fill(~eff_act_mask, float("-inf"))

        # Append WAIT action logit at index A when `wait_legal` is provided
        if self.mp_cfg.use_wait_action and mp_extras.wait_legal is not None:
            ss_idx = enc["self_seat_tok_idx"]  # [B]
            h_self_seat = h_tok_out[torch.arange(B, device=h_tok_out.device), ss_idx]  # [B, d]
            h_wait = self.wait_opt_emb.to(h_state.dtype).unsqueeze(0) + self.wait_opt_proj(
                torch.cat([h_state, h_self_seat], dim=-1).to(self.wait_opt_proj.weight.dtype)
            ).to(h_state.dtype)
            if self.mp_cfg.use_wait_state_features:
                w_streak = (
                    mp_extras.wait_streak_frac.float().unsqueeze(1)
                    if mp_extras.wait_streak_frac is not None
                    else h_state.new_zeros((B, 1), dtype=torch.float32)
                )
                w_rel = (
                    mp_extras.waiting_rel_seats.float()
                    if mp_extras.waiting_rel_seats is not None
                    else h_state.new_zeros((B, 4), dtype=torch.float32)
                )
                w_act_allies = (enc["n_active_allies"].float() / 3.0).clamp(0.0, 1.0).unsqueeze(1)
                w_feats = torch.cat([w_streak, w_rel, w_act_allies], dim=-1)  # [B, 6]
                h_wait = h_wait + self.wait_feat_proj(w_feats.to(self.wait_feat_proj.weight.dtype)).to(h_state.dtype)
            if self.mp_cfg.use_coop_summary_features:
                ws_f = enc["wait_synergy_feats"]  # [B, 4] (exact 0 for 1-seat)
                h_wait = h_wait + self.wait_synergy_proj(ws_f.to(self.wait_synergy_proj.weight.dtype)).to(h_state.dtype)
            e_wait_k = self.wait_kind_emb.to(h_state.dtype).view(1, 1, d).expand(B, 1, d)
            if base.cfg.fp32_heads:
                with torch.autocast(h_wait.device.type, enabled=False):
                    z_wait = base.head_combat(h_wait[:, None, :].float(), h_state.float(), e_wait_k.float())
            else:
                z_wait = base.head_combat(h_wait[:, None, :], h_state, e_wait_k)
            z_wait = (z_wait.float() + self.wait_logit_bias.float()).masked_fill(
                ~mp_extras.wait_legal[:, None], float("-inf")
            )
            logits = torch.cat([logits, z_wait], dim=1)

        if not compute_value:
            return logits, None, None

        x_val = x.detach() if base.cfg.valve else x
        e_priv = x_val.new_zeros(B, 0, d)
        ppad = torch.zeros(B, 0, dtype=torch.bool, device=x_val.device)
        v_combat, v_run = base.value(x_val, ~tr_mask, e_priv, ppad)
        return logits, v_combat, v_run

    def policy(
        self,
        batch: Batch,
        mp_extras: MultiSeatExtras | None = None,
        *,
        bf16: bool | None = None,
    ) -> Tensor:
        """Inference-only policy logits `[B, A]` (solo) or `[B, A + 1]` (with WAIT slot)."""
        if self._is_solo_fast_path(batch, mp_extras):
            return self.base.policy(self._sanitize_batch_for_base(batch), bf16=bf16)
        assert mp_extras is not None
        dev = batch["tok_mask"].device
        with self.base._autocast(dev, bf16):
            enc = self._encode_trunk_input_mp(batch, mp_extras)
            logits, _, _ = self._run_trunk_and_heads_mp(enc, batch["act_mask"], mp_extras, compute_value=False)
            return logits

    def forward(
        self,
        batch: Batch,
        mp_extras: MultiSeatExtras | None = None,
        *,
        bf16: bool | None = None,
    ) -> StudentOut:
        """Full forward returning `StudentOut` (fp32 logits, logp, v_combat, v_run, value, is_combat)."""
        if self._is_solo_fast_path(batch, mp_extras):
            return self.base.forward(self._sanitize_batch_for_base(batch), bf16=bf16)
        assert mp_extras is not None
        dev = batch["tok_mask"].device
        with self.base._autocast(dev, bf16):
            enc = self._encode_trunk_input_mp(batch, mp_extras)
            logits, v_combat, v_run = self._run_trunk_and_heads_mp(
                enc, batch["act_mask"], mp_extras, compute_value=True
            )
        assert v_combat is not None and v_run is not None
        logp = torch.log_softmax(logits.float(), dim=-1)
        is_combat: Tensor = enc["is_combat"]
        value = torch.where(is_combat, v_combat, v_run)
        return StudentOut(logits=logits, logp=logp, v_combat=v_combat, v_run=v_run, value=value, is_combat=is_combat)


# --------------------------------------------------------------------------- ValueNorm (MAPPO) & Centralized Team Critic


class ValueNorm(nn.Module):
    """MAPPO-style EMA running target normalizer (Yu et al., NeurIPS 2022).

    Maintains debiased running mean & variance in fp64 buffers persisted in `state_dict`
    so value targets stay unit-scaled across 1/2/3/4 seats and resume seamlessly.
    """

    running_mean: Tensor
    running_mean_sq: Tensor
    debiasing_term: Tensor

    def __init__(self, beta: float = 0.995, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.register_buffer("running_mean", torch.zeros((), dtype=torch.float64))
        self.register_buffer("running_mean_sq", torch.zeros((), dtype=torch.float64))
        self.register_buffer("debiasing_term", torch.zeros((), dtype=torch.float64))

    def mean_std(self) -> tuple[Tensor, Tensor]:
        denom = self.debiasing_term.clamp_min(self.epsilon)
        mean = self.running_mean / denom
        mean_sq = self.running_mean_sq / denom
        var = (mean_sq - mean * mean).clamp_min(1e-2)
        return mean.float(), torch.sqrt(var).float()

    @property
    def mean(self) -> Tensor:
        return self.mean_std()[0]

    @property
    def std(self) -> Tensor:
        return self.mean_std()[1]

    @torch.no_grad()
    def update(self, targets: Tensor) -> None:
        t = targets.detach().to(device=self.running_mean.device, dtype=torch.float64).reshape(-1)
        fin = torch.isfinite(t)
        if not bool(fin.any()):
            return
        t = t[fin]
        b_mean = t.mean()
        b_sq = (t * t).mean()
        self.running_mean.mul_(self.beta).add_(b_mean, alpha=1.0 - self.beta)
        self.running_mean_sq.mul_(self.beta).add_(b_sq, alpha=1.0 - self.beta)
        self.debiasing_term.mul_(self.beta).add_(1.0 - self.beta)

    @torch.no_grad()
    def initialize_from_targets(self, targets: Tensor) -> None:
        """Directly initialize debiased running mean/std from true complete-episode MC returns."""
        t = targets.detach().to(device=self.running_mean.device, dtype=torch.float64).reshape(-1)
        fin = torch.isfinite(t)
        if not bool(fin.any()):
            return
        t = t[fin]
        self.running_mean.copy_(t.mean())
        self.running_mean_sq.copy_((t * t).mean())
        self.debiasing_term.fill_(1.0)

    def normalize(self, x: Tensor, *, sync_free: bool = False) -> Tensor:
        if sync_free:
            mean, std = self.mean_std()
            active = (self.debiasing_term > 0.0).to(x.device)
            return torch.where(active, (x.float() - mean.to(x.device)) / std.to(x.device), x.float())
        if float(self.debiasing_term.item()) <= 0.0:
            return x.float()
        mean, std = self.mean_std()
        return (x.float() - mean.to(x.device)) / std.to(x.device)

    def denormalize(self, x: Tensor, *, sync_free: bool = False) -> Tensor:
        if sync_free:
            mean, std = self.mean_std()
            active = (self.debiasing_term > 0.0).to(x.device)
            return torch.where(active, x.float() * std.to(x.device) + mean.to(x.device), x.float())
        if float(self.debiasing_term.item()) <= 0.0:
            return x.float()
        mean, std = self.mean_std()
        return x.float() * std.to(x.device) + mean.to(x.device)


class CriticOut(NamedTuple):
    """Centralized team critic outputs (all fp32, `value` always in raw return scale)."""

    value: Tensor                 # [B] predicted team discounted return (denormalized if ValueNorm active)
    pwin_logit: Tensor            # [B] predicted team win logit (`sigmoid(pwin_logit)` = team win prob)
    v_combat: Tensor              # [B]
    v_run: Tensor                 # [B]
    value_logits: Tensor | None = None  # [B, K] HL-Gauss bin logits when `value_bins > 0`, else None


@dataclass
class TeamCriticExtras:
    """Privileged CTDE inputs fed ONLY to `CentralizedTeamCritic` (NEVER to Actor).

    Includes:
      - All seats' private-screen options (`critic_private_screens()`)
      - Current acting seat index (`acting_seat`)
      - Per-seat teammate role types (`clean`, `eps`, `subopt`, `old_ckpt`, `impatient`, `greedy_atk`, `greedy_def`)
        and per-seat `eps` rate (strictly hidden from Actor!).
    """

    n_seats: Tensor  # [B] int64
    priv_opt_seat: Tensor | None = None  # [B, M_p] int64 (0..3)
    priv_opt_screen: Tensor | None = None  # [B, M_p] int64 (0..15)
    priv_opt_kind: Tensor | None = None  # [B, M_p] int64 (0..8)
    priv_opt_entity_id: Tensor | None = None  # [B, M_p] int64
    priv_opt_cont: Tensor | None = None  # [B, M_p, 4] float32
    priv_opt_mask: Tensor | None = None  # [B, M_p] bool
    acting_seat: Tensor | None = None  # [B] int64 (0..3)
    seat_role_types: Tensor | None = None  # [B, 4] int64 in 0..N_CRITIC_ROLE_TYPES-1
    seat_role_eps: Tensor | None = None  # [B, 4] float32 in [0, 1]
    waiting_seats: Tensor | None = None  # [B, 4] bool (absolute seat waiting flags; ANALYSIS §3.2)

    def to(self, device: torch.device | str) -> "TeamCriticExtras":
        dev = torch.device(device)
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            kwargs[f.name] = v.to(dev, non_blocking=True) if torch.is_tensor(v) else v
        return TeamCriticExtras(**kwargs)


def collate_team_critic_extras(
    n_seats_list: Sequence[int],
    all_priv_opts_list: Sequence[Sequence[CommPrivateOption]],
    layout: TokenLayout,
    device: torch.device | str = "cpu",
    *,
    acting_seats: Sequence[int] | None = None,
    seat_role_types_list: Sequence[Sequence[int] | None] | None = None,
    seat_role_eps_list: Sequence[Sequence[float] | None] | None = None,
    waiting_seats_list: Sequence[Sequence[bool] | None] | None = None,
    pin_memory: bool = False,
) -> TeamCriticExtras:
    """Pack all seats' private options + privileged teammate types + waiting_seats for centralized critic."""
    B = len(n_seats_list)
    dev = torch.device(device)
    use_pin = bool(pin_memory) and torch.cuda.is_available()

    def _arr_to_dev(arr: np.ndarray) -> Tensor:
        t = torch.from_numpy(arr)
        if use_pin:
            t = t.pin_memory()
        return t.to(dev, non_blocking=use_pin) if dev.type != "cpu" else t

    ns_np = np.asarray(n_seats_list, dtype=np.int64)
    max_p = max((len(opts) for opts in all_priv_opts_list), default=0)

    act_s_t = (
        _arr_to_dev(np.asarray([max(0, min(3, int(s))) for s in acting_seats], dtype=np.int64))
        if acting_seats is not None
        else None
    )
    role_t: Tensor | None = None
    eps_t: Tensor | None = None
    if seat_role_types_list is not None and any(r is not None for r in seat_role_types_list):
        r_np = np.zeros((B, 4), dtype=np.int64)
        e_np = np.zeros((B, 4), dtype=np.float32)
        for i in range(B):
            rr = seat_role_types_list[i]
            if rr is not None:
                for s in range(min(4, len(rr))):
                    r_np[i, s] = max(0, min(N_CRITIC_ROLE_TYPES - 1, int(rr[s])))
            if seat_role_eps_list is not None and seat_role_eps_list[i] is not None:
                ee = seat_role_eps_list[i]
                assert ee is not None
                for s in range(min(4, len(ee))):
                    e_np[i, s] = float(np.clip(ee[s], 0.0, 1.0))
        role_t = _arr_to_dev(r_np)
        eps_t = _arr_to_dev(e_np)

    wait_s_t: Tensor | None = None
    if waiting_seats_list is not None and any(w is not None for w in waiting_seats_list):
        w_np = np.zeros((B, 4), dtype=np.bool_)
        for i in range(B):
            ww = waiting_seats_list[i]
            if ww is not None:
                for s in range(min(4, len(ww))):
                    w_np[i, s] = bool(ww[s])
        wait_s_t = _arr_to_dev(w_np)

    if max_p == 0:
        return TeamCriticExtras(
            n_seats=_arr_to_dev(ns_np),
            acting_seat=act_s_t,
            seat_role_types=role_t,
            seat_role_eps=eps_t,
            waiting_seats=wait_s_t,
        )

    p_st = np.zeros((B, max_p), dtype=np.int64)
    p_sc = np.zeros((B, max_p), dtype=np.int64)
    p_kd = np.zeros((B, max_p), dtype=np.int64)
    p_id = np.zeros((B, max_p), dtype=np.int64)
    p_ct = np.zeros((B, max_p, COMM_OPT_CONT_DIM), dtype=np.float32)
    p_mk = np.zeros((B, max_p), dtype=np.bool_)
    for i, opts in enumerate(all_priv_opts_list):
        for j, o in enumerate(opts):
            p_st[i, j] = max(0, min(3, int(o.seat)))
            p_sc[i, j] = max(0, min(15, int(o.screen_kind)))
            p_kd[i, j] = max(0, min(8, int(o.option_kind)))
            p_id[i, j] = resolve_global_entity_row(layout, o.entity_cat, o.entity_vocab_id)
            p_ct[i, j, 0] = _symlog_scalar(float(o.price) * 0.1) if o.price >= 0 else 0.0
            p_ct[i, j, 1] = 1.0 if o.price < 0 else 0.0
            p_ct[i, j, 2] = _symlog_scalar(float(o.amount))
            p_ct[i, j, 3] = float(o.flags & 0xFF) / 255.0
            p_mk[i, j] = True

    return TeamCriticExtras(
        n_seats=_arr_to_dev(ns_np),
        priv_opt_seat=_arr_to_dev(p_st),
        priv_opt_screen=_arr_to_dev(p_sc),
        priv_opt_kind=_arr_to_dev(p_kd),
        priv_opt_entity_id=_arr_to_dev(p_id),
        priv_opt_cont=_arr_to_dev(p_ct),
        priv_opt_mask=_arr_to_dev(p_mk),
        acting_seat=act_s_t,
        seat_role_types=role_t,
        seat_role_eps=eps_t,
        waiting_seats=wait_s_t,
    )


class CentralizedTeamCritic(nn.Module):
    """Training-only Centralized Critic seeing full-team state + privileged private screens & teammate types.

    Supports:
      - Initializing directly from the pretrained student backbone (`from_student(student, ...)`)
        with optional frozen trunk or slow backbone LR (replacing scratch 256d training).
      - Built-in `ValueNorm` target normalization (`use_value_norm=True`).
      - Privileged teammate role type + `eps` injection (`acting_seat`, `seat_role_types`, `seat_role_eps`)
        strictly isolated from Actor (CTDE).
    """

    def __init__(
        self,
        layout: TokenLayout,
        catalog: Catalog | None,
        cfg: StudentConfig | None = None,
        *,
        pretrained_encoder: SpireToE2EStudent | None = None,
        freeze_backbone: bool = False,
        unfreeze_top_k: int = 0,
        use_value_norm: bool = True,
        value_bins: int = 0,
        value_vmin: float = -0.5,
        value_vmax: float = 2.5,
        value_sigma: float = 0.05,
    ) -> None:
        super().__init__()
        if int(value_bins) > 0 and bool(use_value_norm):
            raise ValueError(
                "CentralizedTeamCritic: HL-Gauss (`value_bins > 0`) and `ValueNorm` (`use_value_norm=True`) "
                "are mutually exclusive. HL-Gauss projects raw returns onto fixed support [vmin, vmax]; "
                "set `use_value_norm=False` when enabling HL-Gauss."
            )
        if pretrained_encoder is not None:
            self.encoder = pretrained_encoder
            self.cfg = pretrained_encoder.cfg
        else:
            self.cfg = cfg or StudentConfig(
                dim=256,
                n_layers=2,
                n_heads=4,
                ffn=768,
                head_hidden=128,
                value_layers=1,
                d_id=128,
                d_static=64,
                promote_powers=True,
                use_clean_mech=True,
                use_structured_obs=True,
                use_public_inputs_v2=True,
            )
            self.encoder = SpireToE2EStudent(layout, catalog, self.cfg)
        self.freeze_backbone = bool(freeze_backbone)
        self.unfreeze_top_k = 0
        self.use_value_norm = bool(use_value_norm)
        self.value_bins = int(value_bins)
        self.value_vmin = float(value_vmin)
        self.value_vmax = float(value_vmax)
        self.value_sigma = float(value_sigma)
        d = self.cfg.dim
        d_id = self.cfg.d_id
        self.seat_count_emb = nn.Embedding(5, d, padding_idx=0)
        self.acting_seat_emb = nn.Embedding(5, d, padding_idx=0)
        self.teammate_type_proj = nn.Linear(4 * (N_CRITIC_ROLE_TYPES + 1), d, bias=False)
        self.critic_wait_proj = nn.Linear(4, d, bias=False)
        self.priv_opt_proj = nn.Linear(d_id + 4 + 16 + 9 + COMM_OPT_CONT_DIM, d)
        self.pwin_head = nn.Linear(d, 1)
        nn.init.zeros_(self.acting_seat_emb.weight)
        nn.init.zeros_(self.teammate_type_proj.weight)
        nn.init.zeros_(self.critic_wait_proj.weight)
        nn.init.zeros_(self.pwin_head.weight)
        nn.init.zeros_(self.pwin_head.bias)
        self.value_norm: ValueNorm | None = ValueNorm() if self.use_value_norm else None

        # Optional HL-Gauss 51-bin distributional value head (SpireNet v2.0 recipe: Farebrother et al., ICML 2024)
        self.v_combat_dist: nn.Linear | None = None
        self.v_run_dist: nn.Linear | None = None
        if self.value_bins > 0:
            if self.value_bins < 2 or self.value_vmax <= self.value_vmin or self.value_sigma <= 0.0:
                raise ValueError(
                    f"Invalid HL-Gauss config: bins={self.value_bins} vmin={self.value_vmin} "
                    f"vmax={self.value_vmax} sigma={self.value_sigma}"
                )
            edges = torch.linspace(self.value_vmin, self.value_vmax, self.value_bins + 1, dtype=torch.float32)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("val_edges", edges, persistent=False)
            self.register_buffer("val_centers", centers, persistent=False)
            self.v_combat_dist = nn.Linear(d, self.value_bins)
            self.v_run_dist = nn.Linear(d, self.value_bins)
            # Zero weights + maximum-entropy exponential-tilt bias `b_k = alpha * c_k` solved via
            # bisection so E[V_0] == 0.0 exactly while keeping ALL bin logits in O(1) (~[-4.5, +1.0])
            # so gradient updates move probability mass rapidly across the entire [vmin, vmax] support!
            v0 = min(max(0.0, self.value_vmin + 1e-4), self.value_vmax - 1e-4)
            lo_a, hi_a = -20.0, 20.0
            for _ in range(50):
                mid_a = 0.5 * (lo_a + hi_a)
                mean_mid = float((F.softmax(mid_a * centers, dim=-1) * centers).sum().item())
                if mean_mid < v0:
                    lo_a = mid_a
                else:
                    hi_a = mid_a
            alpha0 = 0.5 * (lo_a + hi_a)
            init_bias = alpha0 * centers
            init_bias = init_bias - init_bias.mean()
            for head in (self.v_combat_dist, self.v_run_dist):
                nn.init.zeros_(head.weight)
                with torch.no_grad():
                    head.bias.copy_(init_bias)
            # Freeze unused scalar v_combat / v_run projections inside encoder.value
            if hasattr(self.encoder, "value"):
                for s_name in ("v_combat", "v_run"):
                    s_mod = getattr(self.encoder.value, s_name, None)
                    if s_mod is not None:
                        for p in s_mod.parameters():
                            p.requires_grad_(False)

        # Permanently freeze unused action-head params inside the cloned encoder (saves AdamW state & compute)
        for unused_name in ("head_combat", "head_ooc", "act_refs", "act_norm", "kind"):
            mod = getattr(self.encoder, unused_name, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(False)

        self.configure_backbone_freezing(
            freeze_backbone=self.freeze_backbone,
            unfreeze_top_k=int(unfreeze_top_k),
        )

    def _unused_encoder_param_ids(self) -> set[int]:
        ids: set[int] = set()
        for unused_name in ("head_combat", "head_ooc", "act_refs", "act_norm", "kind"):
            mod = getattr(self.encoder, unused_name, None)
            if mod is not None:
                for p in mod.parameters():
                    ids.add(id(p))
        if self.value_bins > 0 and hasattr(self.encoder, "value"):
            for s_name in ("v_combat", "v_run"):
                s_mod = getattr(self.encoder.value, s_name, None)
                if s_mod is not None:
                    for p in s_mod.parameters():
                        ids.add(id(p))
        return ids

    def _eval_value_head(
        self,
        x_seq: Tensor,
        pad: Tensor,
        e_priv: Tensor,
        ppad: Tensor,
        is_combat: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Evaluate scalar OR HL-Gauss distributional value heads over `[x_seq; e_priv]`.

        Returns `(value, v_combat, v_run, value_logits)` all in fp32 (raw return scale;
        denormalized by `ValueNorm` when scalar + `ValueNorm` active).
        """
        if self.value_bins <= 0:
            v_c, v_r = self.encoder.value(x_seq, pad, e_priv, ppad)
            v_cf = v_c.float()
            v_rf = v_r.float()
            raw_val = torch.where(is_combat, v_cf, v_rf)
            return self._denorm_value(raw_val), self._denorm_value(v_cf), self._denorm_value(v_rf), None

        assert self.v_combat_dist is not None and self.v_run_dist is not None
        val_mod = self.encoder.value
        z = torch.cat([x_seq, e_priv.to(x_seq.dtype)], dim=1)
        keep = ~torch.cat([pad, ppad], dim=1)[:, None, None, :]
        for blk in val_mod.blocks[:-1]:
            z = blk(z, keep)
        z0 = val_mod.blocks[-1].forward_first(z, keep) if len(val_mod.blocks) else z[:, 0]
        with torch.autocast(z0.device.type, enabled=False):
            hs = val_mod.norm(z0.float())
            logits_c = F.linear(hs, self.v_combat_dist.weight.float(), self.v_combat_dist.bias.float())
            logits_r = F.linear(hs, self.v_run_dist.weight.float(), self.v_run_dist.bias.float())
            centers = self.val_centers.to(device=hs.device, dtype=torch.float32)
            v_cf = (F.softmax(logits_c, dim=-1) * centers).sum(dim=-1)
            v_rf = (F.softmax(logits_r, dim=-1) * centers).sum(dim=-1)
            value_logits = torch.where(is_combat.unsqueeze(-1), logits_c, logits_r)
            value = torch.where(is_combat, v_cf, v_rf)
        return value, v_cf, v_rf, value_logits

    @classmethod
    def from_student(
        cls,
        student: MultiSeatSpireStudent | SpireToE2EStudent,
        layout: TokenLayout,
        catalog: Catalog | None = None,
        *,
        freeze_backbone: bool = False,
        unfreeze_top_k: int = 0,
        use_value_norm: bool = True,
        zero_init_value_head: bool = True,
        value_bins: int = 0,
        value_vmin: float = -0.5,
        value_vmax: float = 2.5,
        value_sigma: float = 0.05,
    ) -> "CentralizedTeamCritic":
        """Build a CentralizedTeamCritic initialized from the pretrained student's backbone weights.

        When `zero_init_value_head=True` (default), resets `encoder.value.v_combat` and
        `encoder.value.v_run` output projections to zero so the multiplayer team critic starts
        unbiased (`V_0 == 0`) instead of inheriting single-player return scale (`~+0.84`).
        When `value_bins > 0` (HL-Gauss), `use_value_norm` must be False and the distributional
        heads are initialized with zero weights and a Gaussian bias centered at `V_0 == 0`.
        """
        del catalog
        src_base = student.base if isinstance(student, MultiSeatSpireStudent) else student
        enc_copy = copy.deepcopy(src_base)
        if hasattr(enc_copy, "_eval_static_cache"):
            enc_copy._eval_static_cache = None
        if zero_init_value_head and hasattr(enc_copy, "value"):
            for head_name in ("v_combat", "v_run"):
                head_mod = getattr(enc_copy.value, head_name, None)
                if head_mod is not None:
                    nn.init.zeros_(head_mod.weight)
                    if head_mod.bias is not None:
                        nn.init.zeros_(head_mod.bias)
        return cls(
            layout,
            None,
            pretrained_encoder=enc_copy,
            freeze_backbone=freeze_backbone,
            unfreeze_top_k=unfreeze_top_k,
            use_value_norm=use_value_norm,
            value_bins=int(value_bins),
            value_vmin=float(value_vmin),
            value_vmax=float(value_vmax),
            value_sigma=float(value_sigma),
        )

    def backbone_parameters(self) -> list[nn.Parameter]:
        """Pretrained encoder trunk parameters (excluding value module, unused action heads & privileged critic heads)."""
        skip_ids = {id(p) for p in self.encoder.value.parameters()} | self._unused_encoder_param_ids()
        return [p for p in self.encoder.parameters() if id(p) not in skip_ids]

    def head_parameters(self) -> list[nn.Parameter]:
        """Value head & privileged CTDE projection parameters (always trained at full critic_lr)."""
        skip_ids = {id(p) for p in self.backbone_parameters()} | self._unused_encoder_param_ids()
        return [p for p in self.parameters() if id(p) not in skip_ids]

    def configure_backbone_freezing(self, *, freeze_backbone: bool, unfreeze_top_k: int = 0) -> None:
        """Configure full freeze (`k=0`), partial top-K block + final norm unfreeze (`k>0`), or full unfreeze."""
        self.freeze_backbone = bool(freeze_backbone)
        n_blocks = len(self.encoder.blocks)
        if not self.freeze_backbone:
            self.unfreeze_top_k = 0
            for p in self.backbone_parameters():
                p.requires_grad_(True)
            return
        k = max(0, min(int(unfreeze_top_k), n_blocks))
        self.unfreeze_top_k = k
        for p in self.backbone_parameters():
            p.requires_grad_(False)
        if k > 0:
            for blk in self.encoder.blocks[n_blocks - k :]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            if hasattr(self.encoder, "norm") and self.encoder.norm is not None:
                for p in self.encoder.norm.parameters():
                    p.requires_grad_(True)

    def top_k_unfrozen_parameters(self) -> list[nn.Parameter]:
        """Return trainable top-K encoder blocks + final norm params when partially unfrozen."""
        if not self.freeze_backbone or self.unfreeze_top_k <= 0:
            return []
        n_blocks = len(self.encoder.blocks)
        k = max(0, min(int(self.unfreeze_top_k), n_blocks))
        out: list[nn.Parameter] = []
        for blk in self.encoder.blocks[n_blocks - k :]:
            out.extend(blk.parameters())
        if hasattr(self.encoder, "norm") and self.encoder.norm is not None:
            out.extend(self.encoder.norm.parameters())
        return out

    def set_backbone_trainable(self, trainable: bool) -> None:
        self.configure_backbone_freezing(freeze_backbone=(not bool(trainable)), unfreeze_top_k=0)

    def _encode_priv_opt_tokens(
        self,
        critic_extras: TeamCriticExtras | None,
        B: int,
        d: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        """Encode privileged all-seats private-screen option tokens `(p_tok [B, M_p, D], priv_mask [B, M_p])`."""
        if (
            critic_extras is None
            or critic_extras.priv_opt_mask is None
            or critic_extras.priv_opt_mask.shape[1] == 0
        ):
            return (
                torch.zeros((B, 0, d), dtype=dtype, device=device),
                torch.zeros((B, 0), dtype=torch.bool, device=device),
            )
        assert critic_extras.priv_opt_seat is not None
        assert critic_extras.priv_opt_screen is not None
        assert critic_extras.priv_opt_kind is not None
        assert critic_extras.priv_opt_entity_id is not None
        assert critic_extras.priv_opt_cont is not None
        if self.freeze_backbone:
            with torch.no_grad():
                table = torch.cat(
                    [self.encoder.ids.weight, self.encoder._get_static_rows(self.encoder.ids.weight)], dim=0
                )
                e_id = F.embedding(
                    critic_extras.priv_opt_entity_id.clamp(0, table.shape[0] - 1), table, padding_idx=0
                )
        else:
            table = torch.cat(
                [self.encoder.ids.weight, self.encoder._get_static_rows(self.encoder.ids.weight)], dim=0
            )
            e_id = F.embedding(
                critic_extras.priv_opt_entity_id.clamp(0, table.shape[0] - 1), table, padding_idx=0
            )
        st_oh = F.one_hot(critic_extras.priv_opt_seat.clamp(0, 3), 4).to(e_id.dtype)
        sc_oh = F.one_hot(critic_extras.priv_opt_screen.clamp(0, 15), 16).to(e_id.dtype)
        kd_oh = F.one_hot(critic_extras.priv_opt_kind.clamp(0, 8), 9).to(e_id.dtype)
        feat = torch.cat([e_id, st_oh, sc_oh, kd_oh, critic_extras.priv_opt_cont.to(e_id.dtype)], dim=-1)
        p_tok = self.priv_opt_proj(feat.to(self.priv_opt_proj.weight.dtype)).to(dtype)
        p_tok = p_tok * critic_extras.priv_opt_mask.unsqueeze(-1).to(dtype)
        return p_tok, critic_extras.priv_opt_mask

    def _critic_global_delta(
        self,
        team_batch: Batch,
        critic_extras: TeamCriticExtras | None,
        dtype: torch.dtype,
    ) -> Tensor:
        """Compute privileged global-token conditioning (seat count + acting seat + teammate role types)."""
        if critic_extras is not None:
            ns = critic_extras.n_seats.long().clamp(0, 4)
        else:
            ns = team_batch["cond"][:, 1].long().clamp(0, 4)
        g_delta = self.seat_count_emb(ns).to(dtype)
        if critic_extras is not None and critic_extras.acting_seat is not None:
            act_s_id = (critic_extras.acting_seat.long().clamp(0, 3) + 1) * (ns > 1).long()
            g_delta = g_delta + self.acting_seat_emb(act_s_id).to(dtype)
        if critic_extras is not None and critic_extras.seat_role_types is not None:
            r_oh = F.one_hot(
                critic_extras.seat_role_types.long().clamp(0, N_CRITIC_ROLE_TYPES - 1),
                N_CRITIC_ROLE_TYPES,
            ).float()  # [B, 4, 8]
            if critic_extras.seat_role_eps is not None:
                r_eps = critic_extras.seat_role_eps.float().clamp(0.0, 1.0).unsqueeze(-1)  # [B, 4, 1]
            else:
                r_eps = r_oh.new_zeros((r_oh.shape[0], 4, 1))
            r_feat = torch.cat([r_oh, r_eps], dim=-1).reshape(r_oh.shape[0], -1)  # [B, 36]
            g_delta = g_delta + self.teammate_type_proj(r_feat.to(self.teammate_type_proj.weight.dtype)).to(dtype)
        if critic_extras is not None and critic_extras.waiting_seats is not None:
            w_f = critic_extras.waiting_seats.float() * (ns > 1).float().unsqueeze(-1)  # [B, 4] (exact 0 for 1-seat)
            g_delta = g_delta + self.critic_wait_proj(w_f.to(self.critic_wait_proj.weight.dtype)).to(dtype)
        return g_delta

    def _denorm_value(self, raw_val: Tensor) -> Tensor:
        if self.value_norm is not None:
            return self.value_norm.denormalize(raw_val)
        return raw_val.float()

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _sanitize_team_batch(self, team_batch: Batch, *, sync_free: bool = False) -> Batch:
        """Guard `spire_e2e_student.py:492` when critic disables both StructuredObs and PublicInputsV2.

        Real `flags=15131` SpireHost frames emit `Ent.STRUCT_REF (25)..Ent.PUB_PARENT_MENU (31)` rows
        while `layout.n_types == 25`. Without masking `types >= 25 -> 0`, `SpireToE2EStudent.encode_trunk_input`
        only masks `dec_types` when `structured_obs` or `public_inputs_v2` is enabled, causing an
        `IndexError` in `type_emb`. Masking those rows to `0` keeps `SpireToE2EStudent` untouched.
        """
        if self.encoder.structured_obs is not None or self.encoder.public_inputs_v2 is not None:
            return team_batch
        n_types = self.encoder.type_emb.num_embeddings
        types = team_batch["types"]
        if (not sync_free) and (not bool((types >= n_types).any())):
            return team_batch
        safe_batch = dict(team_batch)
        ext_mask = types >= n_types
        safe_batch["types"] = types.masked_fill(ext_mask, 0)
        if "rel" in team_batch:
            B, T = team_batch["tok_mask"].shape
            A = team_batch["act_mask"].shape[1]
            N = B * T + team_batch["kid_mask"].shape[0] + team_batch["var_mask"].shape[0] + B * A
            safe_batch["rel"] = team_batch["rel"].masked_fill(ext_mask.unsqueeze(-1), N)
        return safe_batch

    def forward(
        self,
        team_batch: Batch,
        critic_extras: TeamCriticExtras | None = None,
        *,
        bf16: bool | None = None,
    ) -> CriticOut:
        dev = team_batch["tok_mask"].device
        safe_team_batch = self._sanitize_team_batch(team_batch)
        with self.encoder._autocast(dev, bf16):
            if self.freeze_backbone:
                # Zero-backward frozen bottom trunk: run input encoder + bottom (L - K) blocks under no_grad,
                # detach, then run optional top-K unfrozen blocks with autograd, and inject privileged CTDE
                # conditioning (g_delta + priv_opt tokens) post-trunk into ValueModule & final norm -> pwin_head.
                n_blocks = len(self.encoder.blocks)
                unfreeze_k = max(0, min(int(self.unfreeze_top_k), n_blocks))
                n_frozen = n_blocks - unfreeze_k
                with torch.no_grad():
                    enc = self.encoder.encode_trunk_input(safe_team_batch)
                    x_tr: Tensor = enc["x_tr"]
                    tr_mask: Tensor = enc["tr_mask"]
                    B, _T_tr, d = x_tr.shape
                    keep = tr_mask[:, None, None, :]
                    x = x_tr
                    for blk in self.encoder.blocks[:n_frozen]:
                        x = blk(x, keep)
                x = x.detach()
                for blk in self.encoder.blocks[n_frozen:]:
                    x = blk(x, keep)
                g_delta = self._critic_global_delta(safe_team_batch, critic_extras, x.dtype)
                x_post = torch.cat([(x[:, 0] + g_delta).unsqueeze(1), x[:, 1:]], dim=1)
                e_priv, p_mask = self._encode_priv_opt_tokens(critic_extras, B, d, x.dtype, x.device)
                is_combat: Tensor = enc["is_combat"]
                value, v_combat, v_run, value_logits = self._eval_value_head(
                    x_post, ~tr_mask, e_priv, ~p_mask, is_combat
                )
                with torch.autocast(x.device.type, enabled=False):
                    h0 = self.encoder.norm(x_post[:, 0].float())
                    pwin_logit = F.linear(h0, self.pwin_head.weight, self.pwin_head.bias).squeeze(-1)
            else:
                enc = self.encoder.encode_trunk_input(safe_team_batch)
                x_tr = enc["x_tr"]
                tr_mask = enc["tr_mask"]
                B, _T_tr, d = x_tr.shape

                # Seat-count + acting-seat + privileged teammate-type embedding on GLOBAL token 0
                g_delta = self._critic_global_delta(safe_team_batch, critic_extras, x_tr.dtype)
                x_tr = torch.cat([(x_tr[:, 0] + g_delta).unsqueeze(1), x_tr[:, 1:]], dim=1)

                # Append all-seats privileged private option tokens (if any)
                p_tok, p_mask = self._encode_priv_opt_tokens(critic_extras, B, d, x_tr.dtype, x_tr.device)
                if p_tok.shape[1] > 0:
                    x_tr = torch.cat([x_tr, p_tok], dim=1)
                    tr_mask = torch.cat([tr_mask, p_mask], dim=1)

                keep = tr_mask[:, None, None, :]
                x = x_tr
                for blk in self.encoder.blocks:
                    x = blk(x, keep)

                e_priv = x.new_zeros(B, 0, d)
                ppad = torch.zeros(B, 0, dtype=torch.bool, device=x.device)
                is_combat = enc["is_combat"]
                value, v_combat, v_run, value_logits = self._eval_value_head(
                    x, ~tr_mask, e_priv, ppad, is_combat
                )
                with torch.autocast(x.device.type, enabled=False):
                    h0 = self.encoder.norm(x[:, 0].float())
                    pwin_logit = F.linear(h0, self.pwin_head.weight, self.pwin_head.bias).squeeze(-1)

        return CriticOut(
            value=value,
            pwin_logit=pwin_logit.float(),
            v_combat=v_combat,
            v_run=v_run,
            value_logits=value_logits,
        )


__all__ = [
    "COMM_MODE_OFF",
    "COMM_MODE_ON",
    "COMM_MODE_SOLO",
    "CRITIC_ROLE_CLEAN",
    "CRITIC_ROLE_EPS",
    "CRITIC_ROLE_GREEDY_ATK",
    "CRITIC_ROLE_GREEDY_DEF",
    "CRITIC_ROLE_IMPATIENT",
    "CRITIC_ROLE_NONE",
    "CRITIC_ROLE_OLD_CKPT",
    "CRITIC_ROLE_SUBOPT",
    "CentralizedTeamCritic",
    "CommPrivateOption",
    "CriticOut",
    "MultiSeatConfig",
    "MultiSeatExtras",
    "MultiSeatSpireStudent",
    "N_CRITIC_ROLE_TYPES",
    "N_REL_SEATS",
    "REL_SEAT_NONE",
    "REL_SEAT_SELF",
    "SingleSeatExtras",
    "TeamCriticExtras",
    "ValueNorm",
    "aux_type_to_critic_role_id",
    "collate_mp_extras",
    "collate_team_critic_extras",
    "compute_rel_seat_id",
    "resolve_global_entity_row",
]
