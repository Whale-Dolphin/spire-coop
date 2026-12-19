"""Zero-initialized Public Inputs v2 encoder (``model.public_inputs_v2``, ``CONTRACT_INPUT_1129.md``).

Routes all additive public-input channels behind ``ResetFlag.PUBLIC_INPUTS_V2`` (bit 13) through
strictly zero-initialized linear output projections (``weight = 0, bias=False``), guaranteeing exact
``0.0`` Step-0 logit/value shift on migrated checkpoints (both 4M non-StructuredObs and 19M StructuredObs
+ Mechs) and full 1.0x Step-1 gradients across every channel:

1. **Item #3 — Owned Relic ``TriggerArmed`` bit** (``RelicFlag.TRIGGER_ARMED``, bit 3 of ``RELICS.FLAGS``):
   Zero-init residual added onto the matching ``Ent.RELIC`` token, conditioned on the relic's ID embedding.
2. **Items #4 / #5 / #6 — Table 21 ``PUB_RUN``** (``Ent.PUB_RUN`` kid -> ``GLOBAL`` token):
   Shop card removal count/price + acting-seat affordability, act normal/elite encounter counts + weak-pool
   remaining + last normal/elite encounter embeddings (reusing existing ``encounter`` embedding table), and
   exact ``?``-room outcome probabilities (``/ 10000.0``).
3. **Items #2 / #7 — Table 22 ``PUB_CARD_META``** (``Ent.PUB_CARD_META`` kids -> owning ``RELIC`` token /
   ``POWER`` kid pre-``phi_kid``, plus ``GLOBAL``):
   ``HistoryCourse`` last non-dupe Attack, ``SwipePower`` stolen card, ``NightmarePower`` chosen card, and
   ``PaelsTooth`` unordered multiset of stored cards — reusing existing ``card``, ``static:card``, and
   ``enchantment`` embeddings plus role, ``EnchantAmount``, ``EnergyCost``, ``BaseDamage``, ``BaseBlock``,
   ``ReplayCount``, ``Flags``, and ``Count``. Exact permutation invariance over multiset rows.
4. **Item #9 + Poison/Doom Phase + Fool Stuck Arrows — Table 23 ``PUB_FOE_PASSIVE``** (``Ent.PUB_FOE_PASSIVE``
   kids -> owning enemy ``CREATURE`` token):
   Guaranteed end-of-turn and next-turn-start passive damage, effective HP+Block ratios/remainders, Fool
   publicly inserted unrecovered ``StuckArrows`` (embedding + normalized count), and all 7 phase/lethal flags
   (masked strictly to rows with active passive damage, stuck arrows, or flags so inactive fights get zero drift).
5. **Item #8 + ``MAD_SCIENCE`` TinkerTime Variants — Table 24 ``PUB_CARD_ROW_EXTRA``** (``Ent.PUB_CARD_ROW_EXTRA``
   kids -> owning ``CARD`` token, NEVER splitting ``CARDS`` multiset rows!):
   Pools ``ReturnsNextTurnCount`` (Bolas/Bounce/ThrummingHatchet returning count & fraction of card row count)
   and ``MAD_SCIENCE`` ``(MadScienceCardType, MadScienceRider, VariantCount)`` embeddings + counts/fractions +
   flags onto the owning ``CARD`` token in exact permutation-invariant order.
6. **Table 25 ``PUB_MAP_NODE_ODDS``** (``Ent.PUB_MAP_NODE_ODDS`` kids -> owning ``MAP_NODE`` token):
   Per-reachable-``?``-node effective room probabilities (``/ 10000.0``) + blacklist/Winged-Boots flags,
   giving exact node-conditioned ``?``-room odds (e.g. parent-neighbor Shop blacklist vs non-blacklisted node).
7. **Table 26 ``PUB_PARENT_MENU``** (``Ent.PUB_PARENT_MENU`` kids -> ``GLOBAL`` token):
   Visible parent menu items/prices/rest options on submenu screens (``CardReward``/``CardSelect``/``Confirm``/
   ``Bundle``), reusing existing ``card``/``relic``/``potion``/``rest_option`` embeddings plus parent/item
   kinds, affordability against acting-seat gold, sale/pending/enabled flags, and slot position in exact
   permutation-invariant order.

All operations use static padded tensor shapes (NO Python loops, NO ``.item()``, NO dynamic shapes) so
forward/backward execute identically under eager CPU/CUDA, ``torch.compile(fullgraph=True)``, and CUDA graphs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CreatureCol,
    G,
    PubCardMetaCol,
    PubCardRowExtraCol,
    PubFoePassiveCol,
    PubMapNodeOddsCol,
    PubParentMenuCol,
    PubRunCol,
    RelicCol,
    SeatCol,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout

PUBLIC_INPUTS_V2_INIT_SEED = 0x50554232  # "PUB2"
N_PCM_ROLES = 8  # 0 pad, 1..4 PubCardMetaRole, 5..7 slack
D_ROLE_EMB = 16
N_STUCK_BUCKETS = 16  # 0 pad, 1..15 stuck arrow counts
D_STUCK_EMB = 16
N_MS_TYPES = 8  # 0 pad, 1..6 CardType
N_MS_RIDERS = 16  # 0 pad, 1..9 TinkerTime.RiderEffect
N_MS_COMBOS = 64  # 0 pad, type*10 + rider (11..39 for all 9 TinkerTime combos + slack)
D_MS_EMB = 16
N_PPM_PKINDS = 16  # 0 pad, Kind 1..13 + slack
N_PPM_IKINDS = 16  # 0 pad, PubParentMenuItemKind 1..9 + slack
N_PPM_VCATS = 8    # 0 NONE, 1..4 PubParentMenuVocabCat + slack
D_PPM_EMB = 8
RELIC_ARMED_NUMS = 1
PRUN_NUMS = 19
PCM_NUMS = 25
PFOE_NUMS = 18
PCREX_NUMS = 14
PMNO_NUMS = 14
PPM_NUMS = 14
_PV2_SINK = 256  # power-of-2 spread sink on CUDA (eliminates atomic contention on masked-out rows)


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _take_tbl(table: Tensor, idx: Tensor, valid: Tensor) -> Tensor:
    """``table[idx]`` where ``valid``, else ``0``; spreads inactive reads across distinct rows for backward safety."""
    alt = torch.arange(idx.shape[0], device=idx.device) % table.shape[0]
    return table[torch.where(valid, idx, alt)] * valid.unsqueeze(-1).to(table.dtype)


def _take_tbl_or_zero_row(table: Tensor, idx: Tensor, valid_id: Tensor, active: Tensor) -> Tensor:
    """Exact equivalent of ``table[torch.where(valid_id, idx, 0)]`` on ``active`` rows (preserving ``table[0]``
    reads and gradients even if ``table[0] != 0``), while spreading inactive rows across distinct indices and
    masking to 0 so inactive rows never serialise atomics on row 0 during backward."""
    alt = torch.arange(idx.shape[0], device=idx.device) % table.shape[0]
    eff_idx = torch.where(active, torch.where(valid_id, idx, 0), alt)
    return table[eff_idx] * active.unsqueeze(-1).to(table.dtype)


class PublicInputsV2Module(nn.Module):
    """Zero-initialized Public Inputs v2 residual module attached to :class:`~spire.model.SpireNet`."""

    def __init__(self, layout: TokenLayout, d_model: int, d_id: int, init_std: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_id = d_id

        # --- Vocab / static layout offsets (reusing existing embedding tables) ---
        self._enc_off, self._enc_rows = layout.regions["encounter"]
        self._card_off, self._card_rows = layout.regions["card"]
        self._ench_off, self._ench_rows = layout.regions["enchantment"]
        self._relic_off, self._relic_rows = layout.regions["relic"]
        self._potion_off, self._potion_rows = layout.regions.get("potion", (0, 0))
        self._rest_opt_off, self._rest_opt_rows = layout.regions.get("rest_option", (0, 0))
        self._card_st_off, self._card_st_rows, self._card_levels = layout.static["card"]
        self.register_buffer(
            "_ppm_cat_off",
            torch.tensor([0, self._card_off, self._relic_off, self._potion_off, self._rest_opt_off], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_ppm_cat_lim",
            torch.tensor([0, self._card_rows, self._relic_rows, self._potion_rows, self._rest_opt_rows], dtype=torch.long),
            persistent=False,
        )

        # --- Existing entity slot indices ---
        self._r_id = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)
        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._seat_id = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._seat_gold = layout.slot(Ent.SEAT, SeatCol.GOLD)
        self._cre_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cre_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)

        # --- Raw slot indices for Ent.PUB_RUN (Table 21) ---
        self._pr_rem_used = layout.slot(Ent.PUB_RUN, PubRunCol.REMOVALS_USED)
        self._pr_rem_price = layout.slot(Ent.PUB_RUN, PubRunCol.NEXT_REMOVAL_PRICE)
        self._pr_norm_vis = layout.slot(Ent.PUB_RUN, PubRunCol.ACT_NORMAL_VISITED)
        self._pr_elite_vis = layout.slot(Ent.PUB_RUN, PubRunCol.ACT_ELITE_VISITED)
        self._pr_weak_len = layout.slot(Ent.PUB_RUN, PubRunCol.ACT_WEAK_POOL_LEN)
        self._pr_last_norm = layout.slot(Ent.PUB_RUN, PubRunCol.LAST_NORMAL_ENCOUNTER)
        self._pr_last_elite = layout.slot(Ent.PUB_RUN, PubRunCol.LAST_ELITE_ENCOUNTER)
        self._pr_p_mon = layout.slot(Ent.PUB_RUN, PubRunCol.UNK_PROB_MONSTER)
        self._pr_p_el = layout.slot(Ent.PUB_RUN, PubRunCol.UNK_PROB_ELITE)
        self._pr_p_tr = layout.slot(Ent.PUB_RUN, PubRunCol.UNK_PROB_TREASURE)
        self._pr_p_sh = layout.slot(Ent.PUB_RUN, PubRunCol.UNK_PROB_SHOP)
        self._pr_p_ev = layout.slot(Ent.PUB_RUN, PubRunCol.UNK_PROB_EVENT)

        # --- Raw slot indices for Ent.PUB_CARD_META (Table 22) ---
        self._pcm_role = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.ROLE)
        self._pcm_cid = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.CARD_ID)
        self._pcm_up = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.UPGRADE_LEVEL)
        self._pcm_ench = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.ENCHANT_ID)
        self._pcm_eamt = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.ENCHANT_AMOUNT)
        self._pcm_ecost = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.ENERGY_COST)
        self._pcm_bdmg = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.BASE_DAMAGE)
        self._pcm_bblk = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.BASE_BLOCK)
        self._pcm_rep = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.REPLAY_COUNT)
        self._pcm_flags = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.FLAGS)
        self._pcm_cnt = layout.slot(Ent.PUB_CARD_META, PubCardMetaCol.COUNT)

        # --- Raw slot indices for Ent.PUB_FOE_PASSIVE (Table 23) ---
        self._pf_end = layout.slot(Ent.PUB_FOE_PASSIVE, PubFoePassiveCol.END_TURN_PASSIVE_DMG)
        self._pf_next = layout.slot(Ent.PUB_FOE_PASSIVE, PubFoePassiveCol.NEXT_TURN_START_DMG)
        self._pf_stuck = layout.slot(Ent.PUB_FOE_PASSIVE, PubFoePassiveCol.STUCK_ARROWS)
        self._pf_flags = layout.slot(Ent.PUB_FOE_PASSIVE, PubFoePassiveCol.FLAGS)

        # --- Raw slot indices for Ent.PUB_CARD_ROW_EXTRA (Table 24) ---
        self._pce_ret = layout.slot(Ent.PUB_CARD_ROW_EXTRA, PubCardRowExtraCol.RETURNS_NEXT_TURN_COUNT)
        self._pce_mstype = layout.slot(Ent.PUB_CARD_ROW_EXTRA, PubCardRowExtraCol.MAD_SCIENCE_CARD_TYPE)
        self._pce_msrider = layout.slot(Ent.PUB_CARD_ROW_EXTRA, PubCardRowExtraCol.MAD_SCIENCE_RIDER)
        self._pce_vcnt = layout.slot(Ent.PUB_CARD_ROW_EXTRA, PubCardRowExtraCol.VARIANT_COUNT)
        self._pce_flags = layout.slot(Ent.PUB_CARD_ROW_EXTRA, PubCardRowExtraCol.FLAGS)

        # --- Raw slot indices for Ent.PUB_MAP_NODE_ODDS (Table 25) ---
        self._pmno_mon = layout.slot(Ent.PUB_MAP_NODE_ODDS, PubMapNodeOddsCol.PROB_MONSTER)
        self._pmno_el = layout.slot(Ent.PUB_MAP_NODE_ODDS, PubMapNodeOddsCol.PROB_ELITE)
        self._pmno_tr = layout.slot(Ent.PUB_MAP_NODE_ODDS, PubMapNodeOddsCol.PROB_TREASURE)
        self._pmno_sh = layout.slot(Ent.PUB_MAP_NODE_ODDS, PubMapNodeOddsCol.PROB_SHOP)
        self._pmno_ev = layout.slot(Ent.PUB_MAP_NODE_ODDS, PubMapNodeOddsCol.PROB_EVENT)
        self._pmno_fl = layout.slot(Ent.PUB_MAP_NODE_ODDS, PubMapNodeOddsCol.FLAGS)

        # --- Raw slot indices for Ent.PUB_PARENT_MENU (Table 26) ---
        self._ppm_pkind = layout.slot(Ent.PUB_PARENT_MENU, PubParentMenuCol.PARENT_KIND)
        self._ppm_ikind = layout.slot(Ent.PUB_PARENT_MENU, PubParentMenuCol.ITEM_KIND)
        self._ppm_vcat = layout.slot(Ent.PUB_PARENT_MENU, PubParentMenuCol.VOCAB_CAT)
        self._ppm_vid = layout.slot(Ent.PUB_PARENT_MENU, PubParentMenuCol.VOCAB_ID)
        self._ppm_price = layout.slot(Ent.PUB_PARENT_MENU, PubParentMenuCol.PRICE)
        self._ppm_amt = layout.slot(Ent.PUB_PARENT_MENU, PubParentMenuCol.AMOUNT)
        self._ppm_fl = layout.slot(Ent.PUB_PARENT_MENU, PubParentMenuCol.FLAGS)
        self._ppm_slot = layout.slot(Ent.PUB_PARENT_MENU, PubParentMenuCol.SLOT_POS)

        # --- Channel 1: Relic TriggerArmed (Item #3) ---
        d_rel = min(d_model, 64)
        rel_in_dim = d_id + RELIC_ARMED_NUMS
        self.relic_armed_ln = nn.LayerNorm(rel_in_dim, elementwise_affine=False)
        self.relic_armed_in = nn.Linear(rel_in_dim, d_rel)
        self.relic_armed_out = nn.Linear(d_rel, d_model, bias=False)

        # --- Channel 2: Table 21 PUB_RUN (Items #4, #5, #6 -> GLOBAL) ---
        d_prun = min(d_model, 128)
        prun_in_dim = 2 * d_id + PRUN_NUMS
        self.prun_ln = nn.LayerNorm(prun_in_dim, elementwise_affine=False)
        self.prun_in = nn.Linear(prun_in_dim, d_prun)
        self.prun_out = nn.Linear(d_prun, d_model, bias=False)

        # --- Channel 3: Table 22 PUB_CARD_META (Items #2, #7 -> RELIC / POWER kid pre-phi_kid + GLOBAL) ---
        d_pcm = min(d_model, 128)
        pcm_in_dim = 3 * d_id + D_ROLE_EMB + PCM_NUMS
        self.pcm_role_emb = nn.Embedding(N_PCM_ROLES, D_ROLE_EMB, padding_idx=0)
        self.pcm_ln = nn.LayerNorm(pcm_in_dim, elementwise_affine=False)
        self.pcm_in = nn.Linear(pcm_in_dim, d_pcm)
        self.pcm_owner_out = nn.Linear(d_pcm, d_model, bias=False)
        self.pcm_global_out = nn.Linear(d_pcm, d_model, bias=False)

        # --- Channel 4: Table 23 PUB_FOE_PASSIVE (Item #9 + Poison/Doom Phase + StuckArrows -> enemy CREATURE) ---
        d_pfoe = min(d_model, 64)
        pfoe_in_dim = D_STUCK_EMB + PFOE_NUMS
        self.pfoe_stuck_emb = nn.Embedding(N_STUCK_BUCKETS, D_STUCK_EMB, padding_idx=0)
        self.pfoe_ln = nn.LayerNorm(pfoe_in_dim, elementwise_affine=False)
        self.pfoe_in = nn.Linear(pfoe_in_dim, d_pfoe)
        self.pfoe_out = nn.Linear(d_pfoe, d_model, bias=False)

        # --- Channel 5: Table 24 PUB_CARD_ROW_EXTRA (Item #8 ReturnsNextTurn + MAD_SCIENCE variants -> CARD) ---
        d_pcrex = min(d_model, 96)
        pcrex_in_dim = 3 * D_MS_EMB + PCREX_NUMS
        self.ms_type_emb = nn.Embedding(N_MS_TYPES, D_MS_EMB, padding_idx=0)
        self.ms_rider_emb = nn.Embedding(N_MS_RIDERS, D_MS_EMB, padding_idx=0)
        self.ms_combo_emb = nn.Embedding(N_MS_COMBOS, D_MS_EMB, padding_idx=0)
        self.pcrex_ln = nn.LayerNorm(pcrex_in_dim, elementwise_affine=False)
        self.pcrex_in = nn.Linear(pcrex_in_dim, d_pcrex)
        self.pcrex_out = nn.Linear(d_pcrex, d_model, bias=False)

        # --- Channel 6: Table 25 PUB_MAP_NODE_ODDS (Winged Boots / per-node ?-room odds -> MAP_NODE) ---
        d_pmno = min(d_model, 64)
        self.pmno_ln = nn.LayerNorm(PMNO_NUMS, elementwise_affine=False)
        self.pmno_in = nn.Linear(PMNO_NUMS, d_pmno)
        self.pmno_out = nn.Linear(d_pmno, d_model, bias=False)

        # --- Channel 7: Table 26 PUB_PARENT_MENU (submenu visible parent items/prices/rest options -> GLOBAL) ---
        d_ppm = min(d_model, 128)
        ppm_in_dim = d_id + 3 * D_PPM_EMB + PPM_NUMS
        self.ppm_pkind_emb = nn.Embedding(N_PPM_PKINDS, D_PPM_EMB, padding_idx=0)
        self.ppm_ikind_emb = nn.Embedding(N_PPM_IKINDS, D_PPM_EMB, padding_idx=0)
        self.ppm_vcat_emb = nn.Embedding(N_PPM_VCATS, D_PPM_EMB, padding_idx=0)
        self.ppm_ln = nn.LayerNorm(ppm_in_dim, elementwise_affine=False)
        self.ppm_in = nn.Linear(ppm_in_dim, d_ppm)
        self.ppm_out = nn.Linear(d_ppm, d_model, bias=False)

        self.reset_deterministic(init_std)

    @property
    def zero_init_param_names(self) -> tuple[str, ...]:
        """Output projection parameter names (relative to this module) that start at exact zero."""
        return (
            "relic_armed_out.weight",
            "prun_out.weight",
            "pcm_owner_out.weight",
            "pcm_global_out.weight",
            "pfoe_out.weight",
            "pcrex_out.weight",
            "pmno_out.weight",
            "ppm_out.weight",
        )

    @torch.no_grad()
    def reset_deterministic(self, init_std: float) -> None:
        """Deterministic initialization independent of global RNG; all output projections start at exact zero."""
        g = torch.Generator().manual_seed(PUBLIC_INPUTS_V2_INIT_SEED)
        zero_outs = {
            id(self.relic_armed_out.weight),
            id(self.prun_out.weight),
            id(self.pcm_owner_out.weight),
            id(self.pcm_global_out.weight),
            id(self.pfoe_out.weight),
            id(self.pcrex_out.weight),
            id(self.pmno_out.weight),
            id(self.ppm_out.weight),
        }
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if id(m.weight) in zero_outs:
                    m.weight.zero_()
                else:
                    m.weight.copy_(torch.empty(m.weight.shape).normal_(0.0, init_std, generator=g))
                if m.bias is not None:
                    m.bias.zero_()
            elif isinstance(m, nn.Embedding):
                m.weight.copy_(torch.empty(m.weight.shape).normal_(0.0, init_std, generator=g))
                if m.padding_idx is not None:
                    m.weight[m.padding_idx].zero_()

    # ------------------------------------------------------------------ Pre-phi_kid: Table 22 PUB_CARD_META
    def apply_pre_kid_v0(
        self,
        P_v0: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        R_owner0: Tensor,
        ids_table: Tensor,
        T: int,
        BT: int,
        v0: int,
        N: int,
    ) -> Tensor:
        """Pool ``Ent.PUB_CARD_META`` kids onto ``P_v0`` (``RELIC`` token OR ``POWER`` kid in ``[0, v0)``) and GLOBAL.

        Called BEFORE ``phi_kid(P_v0[k0:v0])`` so ``PowerStolenCard`` / ``PowerNightmareCard``
        (``OwnerTable = POWERS``) enrich the power kid before ``phi_kid`` pools it onto its creature token.
        """
        Nk = kid_types.shape[0]
        if Nk == 0:
            return P_v0
        dev = kid_types.device
        dtype = ids_table.dtype
        is_pcm = (kid_types == int(Ent.PUB_CARD_META)) & (kid_owner < v0)

        role = torch.where(is_pcm, kid_raw[:, self._pcm_role].long(), 0)
        cid = torch.where(is_pcm, kid_raw[:, self._pcm_cid].long(), 0)
        up = torch.where(is_pcm, kid_raw[:, self._pcm_up].long(), 0)
        ench = torch.where(is_pcm, kid_raw[:, self._pcm_ench].long(), 0)
        eamt = torch.where(is_pcm, kid_raw[:, self._pcm_eamt].long(), -1)
        ecost = torch.where(is_pcm, kid_raw[:, self._pcm_ecost].long(), -1)
        bdmg = torch.where(is_pcm, kid_raw[:, self._pcm_bdmg].long(), -1)
        bblk = torch.where(is_pcm, kid_raw[:, self._pcm_bblk].long(), -1)
        rep = torch.where(is_pcm, kid_raw[:, self._pcm_rep].long(), 0)
        flags = torch.where(is_pcm, kid_raw[:, self._pcm_flags].int(), 0)
        cnt = torch.where(is_pcm, kid_raw[:, self._pcm_cnt].long(), 0)

        cd_ok = is_pcm & (cid > 0) & (cid < self._card_rows)
        e_card = _take_tbl_or_zero_row(ids_table, self._card_off + cid, cd_ok, is_pcm)

        up_cl = up.clamp(0, self._card_levels - 1)
        st_ok = is_pcm & (cid > 0) & (cid < self._card_st_rows)
        e_static = _take_tbl_or_zero_row(ids_table, self._card_st_off + cid * self._card_levels + up_cl, st_ok, is_pcm)

        en_ok = is_pcm & (ench > 0) & (ench < self._ench_rows)
        e_ench = _take_tbl_or_zero_row(ids_table, self._ench_off + ench, en_ok, is_pcm)

        e_role = self.pcm_role_emb(role.clamp(0, N_PCM_ROLES - 1)).to(dtype)

        eamt_miss = eamt < 0
        ecost_miss = ecost < 0
        bdmg_miss = bdmg < 0
        bblk_miss = bblk < 0

        cnt_f = cnt.float()
        up_f = up.float()
        eamt_f = eamt.float().clamp(min=0.0)
        ecost_f = ecost.float().clamp(min=0.0)
        bdmg_f = bdmg.float().clamp(min=0.0)
        bblk_f = bblk.float().clamp(min=0.0)
        rep_f = rep.float().clamp(min=0.0)

        is_pcm_f = is_pcm.to(dtype)
        pcm_nums = torch.stack(
            [
                _symlog(cnt_f),
                (cnt == 1).float(),
                (cnt >= 2).float(),
                up_f * 0.5,
                (up > 0).float(),
                en_ok.float(),
                eamt_miss.float(),
                torch.where(eamt_miss, 0.0, _symlog(eamt_f)),
                ecost_miss.float(),
                torch.where(ecost_miss, 0.0, ecost_f * 0.2),
                ((~ecost_miss) & (ecost == 0)).float(),
                ((~ecost_miss) & (ecost == 1)).float(),
                ((~ecost_miss) & (ecost == 2)).float(),
                ((~ecost_miss) & (ecost >= 3)).float(),
                bdmg_miss.float(),
                torch.where(bdmg_miss, 0.0, _symlog(bdmg_f)),
                bblk_miss.float(),
                torch.where(bblk_miss, 0.0, _symlog(bblk_f)),
                rep_f * (1.0 / 3.0),
                (rep > 0).float(),
                ((flags >> 0) & 1).float(),
                ((flags >> 1) & 1).float(),
                ((flags >> 2) & 1).float(),
                ((flags >> 3) & 1).float(),
                ((flags >> 4) & 1).float(),
            ],
            dim=-1,
        ).to(dtype) * is_pcm_f.unsqueeze(-1)

        pcm_in = torch.cat([e_card, e_static, e_ench, e_role, pcm_nums], dim=-1)
        h_pcm = F.gelu(self.pcm_in(self.pcm_ln(pcm_in)), approximate="tanh")
        mask = is_pcm_f.unsqueeze(-1)
        owner_delta = self.pcm_owner_out(h_pcm) * mask
        glob_delta = self.pcm_global_out(h_pcm) * mask

        sink = _PV2_SINK if dev.type == "cuda" else 1
        sink_rows = v0 + (torch.arange(Nk, device=dev) & (sink - 1))
        pcm_tok = torch.where(kid_owner < BT, kid_owner, R_owner0[kid_owner.clamp(0, N)])
        pcm_g_ok = is_pcm & (pcm_tok < BT)
        dst_own = torch.where(is_pcm, kid_owner, sink_rows)
        dst_glb = torch.where(pcm_g_ok, (pcm_tok // T) * T, sink_rows)

        delta_v0 = P_v0.new_zeros(v0 + sink, P_v0.shape[1])
        delta_v0 = delta_v0.index_add(0, dst_own, owner_delta.to(P_v0.dtype))
        delta_v0 = delta_v0.index_add(0, dst_glb, glob_delta.to(P_v0.dtype))
        return P_v0 + delta_v0[:v0]

    def apply_pre_kid(
        self,
        P: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        R_owner0: Tensor,
        ids_table: Tensor,
        T: int,
        BT: int,
        v0: int,
        N: int,
    ) -> Tensor:
        """Backwards-compatible wrapper updating ``P[:v0]`` via :meth:`apply_pre_kid_v0`."""
        if kid_types.shape[0] == 0:
            return P
        P_v0 = self.apply_pre_kid_v0(P[:v0], kid_types, kid_raw, kid_owner, R_owner0, ids_table, T, BT, v0, N)
        return torch.cat([P_v0, P[v0:]], dim=0)

    # ------------------------------------------------------------------ Post-phi_kid: Flags + PUB_RUN + PUB_FOE_PASSIVE + PUB_CARD_ROW_EXTRA
    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        ids_table: Tensor,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
    ) -> Tensor:
        """Apply zero-init residuals for Relic ``TriggerArmed``, ``PUB_RUN``, ``PUB_FOE_PASSIVE``,
        ``PUB_CARD_ROW_EXTRA``, ``PUB_MAP_NODE_ODDS``, and ``PUB_PARENT_MENU`` directly onto ``P_tok`` (``(BT, d)``)
        before ``in_norm`` without cloning ``P[BT:]`` or single-sink atomic contention."""
        dev = types.device
        dtype = ids_table.dtype
        if tok_types is None or tok_raw is None:
            tok_types = types.new_zeros(N + 2).index_copy(0, dest, types)[:BT]
            tok_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)[:BT]

        # --- Item #3: RelicFlag.TRIGGER_ARMED -> matching RELIC token via small (r_rows, d) LUT ---
        # Armed residual depends solely on the relic's ID embedding (armed_f == 1.0), so evaluating the
        # MLP over the small relic table (~330 rows) and gathering directly onto BT tokens avoids running
        # an M-row (up to 32k) MLP + M-row single-sink index_add, with exact forward & backward parity.
        r_rows = self._relic_rows
        if r_rows > 1:
            e_rel_lut = torch.cat([ids_table[0:1], ids_table[self._relic_off + 1 : self._relic_off + r_rows]], dim=0)
        else:
            e_rel_lut = ids_table[0:1]
        ones_lut = torch.ones((e_rel_lut.shape[0], 1), dtype=dtype, device=dev)
        rel_lut_out = self.relic_armed_out(
            F.gelu(self.relic_armed_in(self.relic_armed_ln(torch.cat([e_rel_lut, ones_lut], dim=-1))), approximate="tanh")
        )
        is_rel_tok = tok_types == int(Ent.RELIC)
        armed_tok = is_rel_tok & (((tok_raw[:, self._r_flags].int() >> 3) & 1) != 0)
        rid_tok = tok_raw[:, self._r_id].long()
        rel_ok_tok = armed_tok & (rid_tok > 0) & (rid_tok < r_rows)
        rel_idx_tok = torch.where(rel_ok_tok, rid_tok, 0)
        alt_rel = torch.arange(BT, device=dev) % rel_lut_out.shape[0]
        rel_delta_tok = (
            rel_lut_out[torch.where(armed_tok, rel_idx_tok, alt_rel)]
            * armed_tok.unsqueeze(-1).to(rel_lut_out.dtype)
        ).to(P_tok.dtype)

        Nk = kid_types.shape[0]
        if Nk == 0:
            return P_tok + rel_delta_tok

        # Gather acting-seat gold (B,) directly via zero-atomic (B, T) reductions (eliminating both
        # int64 indexing_backward_kernel_stride_1 calls and M-row single-sink index_adds!).
        with torch.no_grad():
            tt_bt = tok_types.view(B, T)
            tr_bt = tok_raw.view(B, T, -1)
            is_dec_bt = tt_bt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr_bt[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            is_act_seat_bt = (tt_bt == int(Ent.SEAT)) & (tr_bt[:, :, self._seat_id].long() == act_seat_b.unsqueeze(1))
            gold_b = torch.where(is_act_seat_bt, tr_bt[:, :, self._seat_gold].float().clamp(min=0.0), 0.0).sum(dim=1)

        owner_valid = kid_owner < BT
        owner_safe = torch.where(owner_valid, kid_owner, 0)
        b_kid = (owner_safe // T).clamp(0, B - 1)
        gold_kid = gold_b[b_kid]

        # --- Items #4, #5, #6: Table 21 PUB_RUN -> GLOBAL token ---
        is_prun = (kid_types == int(Ent.PUB_RUN)) & owner_valid
        is_prun_f = is_prun.to(dtype)

        rem_used = kid_raw[:, self._pr_rem_used].float().clamp(min=0.0)
        rem_price = kid_raw[:, self._pr_rem_price].float().clamp(min=0.0)
        norm_vis = kid_raw[:, self._pr_norm_vis].float().clamp(min=0.0)
        elite_vis = kid_raw[:, self._pr_elite_vis].float().clamp(min=0.0)
        weak_len = kid_raw[:, self._pr_weak_len].float().clamp(min=0.0)
        last_norm = torch.where(is_prun, kid_raw[:, self._pr_last_norm].long(), 0)
        last_elite = torch.where(is_prun, kid_raw[:, self._pr_last_elite].long(), 0)
        p_mon = kid_raw[:, self._pr_p_mon].float().clamp(0.0, 10000.0) * 1e-4
        p_el = kid_raw[:, self._pr_p_el].float().clamp(0.0, 10000.0) * 1e-4
        p_tr = kid_raw[:, self._pr_p_tr].float().clamp(0.0, 10000.0) * 1e-4
        p_sh = kid_raw[:, self._pr_p_sh].float().clamp(0.0, 10000.0) * 1e-4
        p_ev = kid_raw[:, self._pr_p_ev].float().clamp(0.0, 10000.0) * 1e-4

        ln_ok = is_prun & (last_norm > 0) & (last_norm < self._enc_rows)
        le_ok = is_prun & (last_elite > 0) & (last_elite < self._enc_rows)
        e_last_norm = _take_tbl_or_zero_row(ids_table, self._enc_off + last_norm, ln_ok, is_prun)
        e_last_elite = _take_tbl_or_zero_row(ids_table, self._enc_off + last_elite, le_ok, is_prun)

        can_afford = (gold_kid >= rem_price).float()
        weak_rem = (weak_len - norm_vis).clamp(min=0.0)
        in_weak = (norm_vis < weak_len).float()

        prun_nums = torch.stack(
            [
                rem_used * 0.2,
                _symlog(rem_used),
                rem_price * 0.005,
                _symlog(rem_price),
                can_afford,
                _symlog(gold_kid - rem_price),
                (rem_price / gold_kid.clamp(min=1.0)).clamp(0.0, 4.0) * 0.25,
                norm_vis * 0.1,
                elite_vis * 0.25,
                weak_len * 0.25,
                weak_rem * 0.25,
                in_weak,
                ln_ok.float(),
                le_ok.float(),
                p_mon,
                p_el,
                p_tr,
                p_sh,
                p_ev,
            ],
            dim=-1,
        ).to(dtype) * is_prun_f.unsqueeze(-1)

        prun_in = torch.cat([e_last_norm, e_last_elite, prun_nums], dim=-1)
        h_prun = F.gelu(self.prun_in(self.prun_ln(prun_in)), approximate="tanh")
        prun_delta = self.prun_out(h_prun) * is_prun_f.unsqueeze(-1)

        # --- Item #9 + Poison/Doom Phase + StuckArrows: Table 23 PUB_FOE_PASSIVE -> enemy CREATURE token ---
        is_pfoe = (kid_types == int(Ent.PUB_FOE_PASSIVE)) & owner_valid
        end_dmg = kid_raw[:, self._pf_end].float().clamp(min=0.0)
        next_dmg = kid_raw[:, self._pf_next].float().clamp(min=0.0)
        stuck_i = torch.where(is_pfoe, kid_raw[:, self._pf_stuck].long().clamp(min=0), 0)
        stuck_f = stuck_i.float()
        pf_flags = kid_raw[:, self._pf_flags].int()
        pfoe_active = is_pfoe & ((end_dmg > 0.0) | (next_dmg > 0.0) | (stuck_i > 0) | (pf_flags != 0))
        pfoe_active_f = pfoe_active.to(dtype)

        e_stuck = self.pfoe_stuck_emb(stuck_i.clamp(0, N_STUCK_BUCKETS - 1)).to(dtype) * pfoe_active_f.unsqueeze(-1)
        is_owner_cre = pfoe_active & (tok_types[owner_safe] == int(Ent.CREATURE))
        ehp = torch.where(
            is_owner_cre,
            tok_raw[owner_safe, self._cre_hp].float().clamp(min=0.0)
            + tok_raw[owner_safe, self._cre_block].float().clamp(min=0.0),
            0.0,
        )
        ehp_safe = ehp.clamp(min=1.0)
        pfoe_nums = torch.stack(
            [
                _symlog(end_dmg),
                (end_dmg > 0.0).float(),
                (end_dmg / ehp_safe).clamp(0.0, 2.0),
                _symlog(ehp - end_dmg),
                _symlog(next_dmg),
                (next_dmg > 0.0).float(),
                (next_dmg / ehp_safe).clamp(0.0, 2.0),
                _symlog(ehp - next_dmg),
                stuck_f * 0.25,
                _symlog(stuck_f),
                (stuck_i > 0).float(),
                ((pf_flags >> 0) & 1).float(),
                ((pf_flags >> 1) & 1).float(),
                ((pf_flags >> 2) & 1).float(),
                ((pf_flags >> 3) & 1).float(),
                ((pf_flags >> 4) & 1).float(),
                ((pf_flags >> 5) & 1).float(),
                ((pf_flags >> 6) & 1).float(),
            ],
            dim=-1,
        ).to(dtype) * pfoe_active_f.unsqueeze(-1)

        pfoe_in = torch.cat([e_stuck, pfoe_nums], dim=-1)
        h_pfoe = F.gelu(self.pfoe_in(self.pfoe_ln(pfoe_in)), approximate="tanh")
        pfoe_delta = self.pfoe_out(h_pfoe) * pfoe_active_f.unsqueeze(-1)

        # --- Item #8 ReturnsNextTurnCount + MAD_SCIENCE variants: Table 24 PUB_CARD_ROW_EXTRA -> CARD token ---
        is_pcrex = (kid_types == int(Ent.PUB_CARD_ROW_EXTRA)) & owner_valid
        is_pcrex_f = is_pcrex.to(dtype)

        ret_cnt = torch.where(is_pcrex, kid_raw[:, self._pce_ret].float().clamp(min=0.0), 0.0)
        ms_type = torch.where(is_pcrex, kid_raw[:, self._pce_mstype].long().clamp(0, N_MS_TYPES - 1), 0)
        ms_rider = torch.where(is_pcrex, kid_raw[:, self._pce_msrider].long().clamp(0, N_MS_RIDERS - 1), 0)
        var_cnt = torch.where(is_pcrex, kid_raw[:, self._pce_vcnt].float().clamp(min=0.0), 0.0)
        pce_flags = torch.where(is_pcrex, kid_raw[:, self._pce_flags].int(), 0)

        is_ms = is_pcrex & (((pce_flags & 1) != 0) | (ms_type > 0) | (ms_rider > 0))
        ms_combo_idx = torch.where(is_ms, (ms_type * 10 + ms_rider).clamp(0, N_MS_COMBOS - 1), 0)

        e_ms_type = self.ms_type_emb(ms_type).to(dtype) * is_pcrex_f.unsqueeze(-1)
        e_ms_rider = self.ms_rider_emb(ms_rider).to(dtype) * is_pcrex_f.unsqueeze(-1)
        e_ms_combo = self.ms_combo_emb(ms_combo_idx).to(dtype) * is_pcrex_f.unsqueeze(-1)

        is_owner_card = is_pcrex & (tok_types[owner_safe] == int(Ent.CARD))
        c_cnt = torch.where(is_owner_card, tok_raw[owner_safe, self._c_cnt].float().clamp(min=1.0), 1.0)
        c_zone = torch.where(is_owner_card, tok_raw[owner_safe, self._c_zone].long().clamp(min=0), 0)

        pcrex_nums = torch.stack(
            [
                _symlog(ret_cnt),
                (ret_cnt > 0.0).float(),
                (ret_cnt / c_cnt).clamp(0.0, 1.0),
                ((ret_cnt >= c_cnt) & (ret_cnt > 0.0)).float(),
                _symlog(var_cnt),
                (var_cnt > 0.0).float(),
                (var_cnt / c_cnt).clamp(0.0, 1.0),
                ((var_cnt >= c_cnt) & (var_cnt > 0.0)).float(),
                ((pce_flags >> 0) & 1).float(),
                ((pce_flags >> 1) & 1).float(),
                (c_zone == int(Zone.HAND)).float(),
                (c_zone == int(Zone.DRAW)).float(),
                (c_zone == int(Zone.DISCARD)).float(),
                (c_zone == int(Zone.DECK)).float(),
            ],
            dim=-1,
        ).to(dtype) * is_pcrex_f.unsqueeze(-1)

        pcrex_in = torch.cat([e_ms_type, e_ms_rider, e_ms_combo, pcrex_nums], dim=-1)
        h_pcrex = F.gelu(self.pcrex_in(self.pcrex_ln(pcrex_in)), approximate="tanh")
        pcrex_delta = self.pcrex_out(h_pcrex) * is_pcrex_f.unsqueeze(-1)

        # --- Table 25 PUB_MAP_NODE_ODDS -> owning MAP_NODE token (Winged Boots / per-node ?-room odds) ---
        is_pmno = (kid_types == int(Ent.PUB_MAP_NODE_ODDS)) & owner_valid
        is_pmno_f = is_pmno.to(dtype)

        mn_mon = kid_raw[:, self._pmno_mon].float().clamp(0.0, 10000.0) * 1e-4
        mn_el = kid_raw[:, self._pmno_el].float().clamp(0.0, 10000.0) * 1e-4
        mn_tr = kid_raw[:, self._pmno_tr].float().clamp(0.0, 10000.0) * 1e-4
        mn_sh = kid_raw[:, self._pmno_sh].float().clamp(0.0, 10000.0) * 1e-4
        mn_ev = kid_raw[:, self._pmno_ev].float().clamp(0.0, 10000.0) * 1e-4
        mn_fl = kid_raw[:, self._pmno_fl].int()

        pmno_nums = torch.stack(
            [
                mn_mon,
                mn_el,
                mn_tr,
                mn_sh,
                mn_ev,
                (mn_mon > 0.0).float(),
                (mn_el > 0.0).float(),
                (mn_tr > 0.0).float(),
                (mn_sh > 0.0).float(),
                ((mn_fl >> 0) & 1).float(),
                ((mn_fl >> 1) & 1).float(),
                ((mn_fl >> 2) & 1).float(),
                ((mn_fl >> 3) & 1).float(),
                ((mn_fl >> 4) & 1).float(),
            ],
            dim=-1,
        ).to(dtype) * is_pmno_f.unsqueeze(-1)

        h_pmno = F.gelu(self.pmno_in(self.pmno_ln(pmno_nums)), approximate="tanh")
        pmno_delta = self.pmno_out(h_pmno) * is_pmno_f.unsqueeze(-1)

        # --- Table 26 PUB_PARENT_MENU -> GLOBAL token (submenu visible parent items/prices/rest options) ---
        is_ppm = (kid_types == int(Ent.PUB_PARENT_MENU)) & owner_valid
        is_ppm_f = is_ppm.to(dtype)

        pkind = torch.where(is_ppm, kid_raw[:, self._ppm_pkind].long().clamp(0, N_PPM_PKINDS - 1), 0)
        ikind = torch.where(is_ppm, kid_raw[:, self._ppm_ikind].long().clamp(0, N_PPM_IKINDS - 1), 0)
        vcat = torch.where(is_ppm, kid_raw[:, self._ppm_vcat].long().clamp(0, N_PPM_VCATS - 1), 0)
        vid = torch.where(is_ppm, kid_raw[:, self._ppm_vid].long(), 0)
        price = torch.where(is_ppm, kid_raw[:, self._ppm_price].float(), -1.0)
        amt = torch.where(is_ppm, kid_raw[:, self._ppm_amt].float(), -1.0)
        ppm_fl = torch.where(is_ppm, kid_raw[:, self._ppm_fl].int(), 0)
        slot_pos = torch.where(is_ppm, kid_raw[:, self._ppm_slot].float().clamp(0.0, 32.0), 0.0)

        vcat_idx = vcat.clamp(0, 4)
        vid_ok = is_ppm & (vcat_idx > 0) & (vid > 0) & (vid < self._ppm_cat_lim[vcat_idx])
        e_ppm_item = _take_tbl(ids_table, self._ppm_cat_off[vcat_idx] + vid.clamp(min=0), vid_ok)

        e_pkind = self.ppm_pkind_emb(pkind).to(dtype) * is_ppm_f.unsqueeze(-1)
        e_ikind = self.ppm_ikind_emb(ikind).to(dtype) * is_ppm_f.unsqueeze(-1)
        e_vcat = self.ppm_vcat_emb(vcat).to(dtype) * is_ppm_f.unsqueeze(-1)

        has_price = price >= 0.0
        price_pos = price.clamp(min=0.0)
        has_amt = amt >= 0.0
        amt_pos = amt.clamp(min=0.0)

        ppm_nums = torch.stack(
            [
                vid_ok.float(),
                has_price.float(),
                torch.where(has_price, _symlog(price_pos), 0.0),
                torch.where(has_price, price_pos * 0.005, 0.0),
                torch.where(has_price, (gold_kid >= price_pos).float(), 0.0),
                torch.where(has_price, _symlog(gold_kid - price_pos), 0.0),
                torch.where(has_price, (price_pos / gold_kid.clamp(min=1.0)).clamp(0.0, 4.0) * 0.25, 0.0),
                has_amt.float(),
                torch.where(has_amt, _symlog(amt_pos), 0.0),
                ((ppm_fl >> 0) & 1).float(),
                ((ppm_fl >> 1) & 1).float(),
                ((ppm_fl >> 2) & 1).float(),
                ((ppm_fl >> 3) & 1).float(),
                slot_pos * 0.0625,
            ],
            dim=-1,
        ).to(dtype) * is_ppm_f.unsqueeze(-1)

        ppm_in = torch.cat([e_ppm_item, e_pkind, e_ikind, e_vcat, ppm_nums], dim=-1)
        h_ppm = F.gelu(self.ppm_in(self.ppm_ln(ppm_in)), approximate="tanh")
        ppm_delta = self.ppm_out(h_ppm) * is_ppm_f.unsqueeze(-1)

        # Fuse all 5 mutually-exclusive post-kid channels into ONE spread-sink scatter onto (BT + sink, d).
        any_post = is_prun | pfoe_active | is_pcrex | is_pmno | is_ppm
        post_delta = (prun_delta + pfoe_delta + pcrex_delta + pmno_delta + ppm_delta).to(P_tok.dtype)
        sink = _PV2_SINK if dev.type == "cuda" else 1
        sink_rows = BT + (torch.arange(Nk, device=dev) & (sink - 1))
        dst = torch.where(any_post, kid_owner, sink_rows)
        delta_tok = P_tok.new_zeros(BT + sink, P_tok.shape[1]).index_add(0, dst, post_delta)[:BT]
        return P_tok + rel_delta_tok + delta_tok

    def apply_post_kid(
        self,
        P: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        kid_types: Tensor,
        kid_raw: Tensor,
        kid_owner: Tensor,
        ids_table: Tensor,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
    ) -> Tensor:
        """Backwards-compatible wrapper updating ``P[:BT]`` via :meth:`apply_post_kid_tok`."""
        P_tok = self.apply_post_kid_tok(
            P[:BT], types, raw, dest, kid_types, kid_raw, kid_owner, ids_table, T, BT, B, N,
            tok_types=tok_types, tok_raw=tok_raw,
        )
        return torch.cat([P_tok, P[BT:]], dim=0)
