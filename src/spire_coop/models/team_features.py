"""Multiplayer team feature enhancement for GlobalPolicy (`SpireToE2EStudent`).

Attaches a single strictly zero-initialized trainable module `net.team_features`
(all new state_dict keys prefixed with `team_features.`) and binds strictly onto
the existing Dense (`SpireToE2EStudent.encode_trunk_input`) and Packed
(`packed_student.encode_frontend_packed`) hooks so BOTH paths produce identical
logits and gradients with a single backbone forward per raw multiplayer frame.

Implemented enhancements (reading solely from standard `Sample` tensors produced
by `Tokenizer.encode`, so `GlobalPolicy.encode`, `ooc_diagnose.restore`, and
`global_sft` tokenized caches work identically without schema/cache changes):
  1. Player Screen (`SEAT_SCREEN0..3` packed in `Ent.SEAT` derived `acts` bits 1..4):
     zero-init screen embedding + relative-to-current-screen flags on every `Ent.SEAT`.
  2. Treasure / Option Specific Voter Identity (`OptionCol.FLAGS` bits 7..10):
     zero-init 12-dim voter/collision projection + memory-efficient `bmm` voter-seat
     token binding (`voter_seat_to_opt`) on `Ent.OPTION` in `extra_token_delta`.
  3. MEND Target & AUX Vocab Collision Fix:
     - `net.decoder` forward hook masks `ActionCol.AUX` id lookup for all verbs
       other than `Verb.CRYSTAL_CLICK`, preventing REST `MEND` target seat indices
       (1/2/3) from colliding with `enum:CrystalSphereToolType` (`<UNK>`/`None`/`Small`).
     - Zero-init MEND target feature projection + MEND action embedding on `Ent.ACTION`
       rows targeting `Ent.SEAT` (including target seat 0 where `AUX == 0`), encoding
       target HP ratio, missing HP, effective 30% heal, overheal waste, lowest-HP ally
       indicator, full-HP flag, actor HP ratio, and actor-target HP gap.
  4. Multiplayer Lowest-Active-Seat Mechanism Summary Bias Mitigation:
     - Replaces `CleanGeneralMech`'s lowest-active-seat (`min(active_seats)`) selection
       with a seat-permutation-symmetric multi-active-seat formulation: active-seat
       entity flags (`c_in_hand`, `c_can_play`, `is_rel_own`, `p_owned`, `p_usable`,
       `pw_on_p`, `is_pet_alive`) cover ALL active seats; `Ent.TURN` incoming damage is
       aggregated per owner seat (fixing multi-seat sum inflation); `Ent.FORECAST` reads
       all four `DMG_SEAT0..3` columns symmetrically; and `global_in`/`global_post`
       consume the uniform mean across active seats (exact match to vanilla B2 on solo
       and all non-combat OOC screens).
     - Injects each seat's own 88-dim per-seat mechanism summary directly onto every
       `Ent.SEAT` token via zero-init `team_features.seat_mech_proj` (gated by `n_seats > 1`).
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from spire_coop.models.clean_mech import (
    CC_FOOL_SHOOT,
    N_CLEAN_CARD_MECH,
    ORB_B_COLS,
    ORB_DARK_EVO_TOT,
    ORB_FRONT_DARK,
    ORB_FRONT_DARK_EVO,
    ORB_FRONT_EVO,
    ORB_FRONT_FROST,
    ORB_FRONT_FROST_EVO,
    ORB_FRONT_GLASS,
    ORB_FRONT_LIGHT,
    ORB_FRONT_PLAS,
    ORB_FROST_PAS,
    ORB_GLASS_PAS,
    ORB_LAST_EVO,
    ORB_LIGHT_PAS,
    ORB_N,
    ORB_N_FROST,
    ORB_N_GLASS,
    PMIT_BUFFER,
    PMIT_HARDENED_SHELL,
    PMIT_HARD_TO_KILL,
    PMIT_INTANGIBLE,
    PMIT_SLIPPERY,
    CleanGeneralMech,
    _symlog,
)
from spire.relic_mech import (
    MECH_SINK_B,
    MECH_SINK_BT,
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
)
from spire.schema import (
    ActionCol,
    CreatureKind,
    ForecastCol,
    G,
    HandFlag,
    ItemZone,
    Kind,
    MapNodeFlag,
    MapNodeState,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionFlag,
    RelicFlag,
    SeatCol,
    Verb,
    Zone,
)
from spire.tactical_mech import FORECAST_IN_DIM, MAP_DP_STEPS
from spire.tokenize import Ent, TokenLayout

TEAM_FEATURES_PREFIX = "team_features."

N_SEATS_MAX = 4
SEAT_SCREEN_VOCAB = 16
SEAT_SCREEN_REL_DIM = 3
OPT_VOTE_DIM = 12
MEND_TGT_DIM = 8
# 52 (per-seat glob_res) + 32 (per-seat deck_dens) + 4 (is_active, symlog(own_inc), own_lethal, symlog(gold))
SEAT_MECH_DIM = 52 + N_CLEAN_CARD_MECH + 4  # 88


def _find_action_aux_id_pos(net: nn.Module, aux_slot: int) -> int:
    """Locate the FeatureDecoder id column index for `Ent.ACTION`'s `ActionCol.AUX`."""
    decoder = getattr(net, "decoder", None)
    if decoder is None or not hasattr(decoder, "id_slot") or not hasattr(decoder, "id_off"):
        return -1
    act_slots = decoder.id_slot[int(Ent.ACTION)].tolist()
    act_offs = decoder.id_off[int(Ent.ACTION)].tolist()
    for pos, (sl, off) in enumerate(zip(act_slots, act_offs)):
        if int(sl) == int(aux_slot) and int(off) > 0:
            return int(pos)
    return -1


@torch.no_grad()
def _compute_per_seat_mech_state(
    cm: CleanGeneralMech,
    fc_dmg_slots: Tensor,
    types: Tensor,
    raw: Tensor,
    rel: Tensor,
    dest: Tensor,
    B: int,
    T: int,
) -> dict[str, Any]:
    """Compute per-seat `(B, 4, ...)` and active-seat-symmetric mechanism features under `no_grad`.

    Fully vectorized, zero host syncs (`.item()` / `bool(.any())`), CUDA-graph & compile safe.
    Matches vanilla `CleanGeneralMech` exactly on 1-seat solo frames and all OOC frames.
    """
    dev = types.device
    BT = B * T
    M = types.shape[0]
    B4 = B * N_SEATS_MAX
    slots = cm._mech_slots
    sink_b = MECH_SINK_B if dev.type == "cuda" else 1
    sink_b4 = (MECH_SINK_B if dev.type == "cuda" else 1)
    sink_bt = MECH_SINK_BT if dev.type == "cuda" else 1

    row_id = torch.arange(M, device=dev)
    sink_b_rows = B + (row_id & (sink_b - 1))
    sink_b4_rows = B4 + (row_id & (sink_b4 - 1))
    sink_bt_rows = (BT + 1) + (row_id & (sink_bt - 1))

    tok_ok = dest < BT
    b_tok = (dest // T).clamp(0, B - 1)
    tok_idx_read = torch.where(tok_ok, dest, BT)

    rel0 = rel[:, 0]
    rel0_tok_ok = (rel0 >= 0) & (rel0 < BT)
    rel0_tok = torch.where(rel0_tok_ok, rel0, BT)
    rel0_b = (rel0 // T).clamp(0, B - 1)

    # ---- Seats: presence & active mask [B, 4] + 16-col seat_bs [B, 4, 16] ----
    is_seat = (types == int(Ent.SEAT)) & tok_ok
    s_seat = raw[:, slots.s_seat].long()
    s_ok = is_seat & (s_seat >= 0) & (s_seat < N_SEATS_MAX)
    s_seat_c = s_seat.clamp(0, N_SEATS_MAX - 1)
    s_b4 = torch.where(s_ok, b_tok * N_SEATS_MAX + s_seat_c, sink_b4_rows)

    is_act_seat_row = s_ok & ((raw[:, slots.s_acts] & 1) != 0)
    act_bs = torch.zeros(B4 + sink_b4, device=dev, dtype=torch.bool).scatter_(
        0, torch.where(is_act_seat_row, b_tok * N_SEATS_MAX + s_seat_c, sink_b4_rows), True
    )[:B4].view(B, N_SEATS_MAX)
    has_any_act = act_bs.any(dim=1)  # [B]
    # Fallback to seat 0 only if no seat has acts bit 0 set (mirrors build_mech_shared)
    act_bs_eff = act_bs.clone()
    act_bs_eff[:, 0] = act_bs_eff[:, 0] | (~has_any_act)
    n_act_b = act_bs_eff.float().sum(dim=1).clamp_min(1.0)  # [B]
    act_w_bs = act_bs_eff.float() / n_act_b.unsqueeze(1)  # [B, 4]

    seat_vals = raw.index_select(1, cm._seat_cols).float()
    seat_bs = torch.zeros((B4 + sink_b4, 16), device=dev, dtype=torch.float32).index_add(
        0, s_b4, seat_vals
    )[:B4].view(B, N_SEATS_MAX, 16)

    seat_hp_bs = seat_bs[:, :, S_HP].clamp_min(0.0)
    seat_block_bs = seat_bs[:, :, S_BLOCK].clamp_min(0.0)
    seat_gold_bs = seat_bs[:, :, S_GOLD].clamp_min(0.0)
    orb_cap_bs = seat_bs[:, :, S_ORB_CAP].clamp_min(0.0)
    pot_slots_bs = seat_bs[:, :, S_POT_SLOTS].clamp_min(0.0)
    stars_bs = seat_bs[:, :, S_STARS].clamp_min(0.0)
    stars_g_bs = seat_bs[:, :, S_STARS_G].clamp_min(0.0)
    arr_avail_s_bs = seat_bs[:, :, S_ARR_AVAIL].clamp_min(0.0)
    mel_bits_bs = seat_bs[:, :, S_MELODY].to(torch.int32).clamp(0, 7)

    # Global kind + shop removal price
    is_glob = (types == int(Ent.GLOBAL)) & tok_ok
    kind_b = torch.zeros(B + sink_b, device=dev, dtype=torch.int32).index_add(
        0, torch.where(is_glob, b_tok, sink_b_rows), raw[:, cm._g_kind].to(torch.int32)
    )[:B]
    is_shop_b = (kind_b == int(Kind.SHOP)).float()
    rem_price_b = torch.full((B,), 75.0, device=dev, dtype=torch.float32)
    if cm._has_pub_v2:
        is_prun = (types == int(Ent.PUB_RUN)) & rel0_tok_ok
        pr_p = raw[:, cm._prun_rem_price].float().clamp_min(0.0)
        has_pr = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_prun, rel0_b, sink_b_rows), torch.ones_like(pr_p)
        )[:B] > 0.5
        pr_sum = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_prun, rel0_b, sink_b_rows), pr_p
        )[:B]
        rem_price_b = torch.where(has_pr & (pr_sum > 0.0), pr_sum, rem_price_b)

    # ---- Creatures: player seat map, active players, alive enemies, per-seat pets ----
    is_cr = (types == int(Ent.CREATURE)) & tok_ok
    cr_kind = raw[:, slots.cr_kind]
    cr_seat = raw[:, slots.cr_seat].long()
    cr_seat_ok = (cr_seat >= 0) & (cr_seat < N_SEATS_MAX)
    cr_seat_c = cr_seat.clamp(0, N_SEATS_MAX - 1)
    cr_in_act = cr_seat_ok & act_bs_eff[b_tok, cr_seat_c]
    cr_alive = is_cr & (raw[:, slots.cr_alive] == 1)
    cr_hit = is_cr & (raw[:, slots.cr_hit] == 1)
    cr_hp = raw[:, slots.cr_hp].float()
    cr_block = raw[:, slots.cr_block].float().clamp_min(0.0)
    is_player_cr = is_cr & (cr_kind == int(CreatureKind.PLAYER)) & cr_seat_ok
    is_act_player = is_player_cr & cr_in_act
    is_enemy_alive = cr_alive & (cr_kind == int(CreatureKind.ENEMY))

    # Token role scatter: 1 = any active player creature, 2 = alive enemy
    tok_role = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.uint8)
    role_idx = torch.where(is_act_player | is_enemy_alive, dest, sink_bt_rows)
    role_val = torch.where(is_act_player, 1, 2).to(torch.uint8)
    tok_role.scatter_(0, role_idx, role_val)

    # Map player creature token index -> seat id in [0..3], -1 otherwise (for per-seat Ent.TURN!)
    tok_player_seat = torch.full((BT + 1 + sink_bt,), -1, device=dev, dtype=torch.long)
    tok_player_seat.scatter_(0, torch.where(is_player_cr, dest, sink_bt_rows), cr_seat_c)

    # Per-seat TURN incoming damage [B, 4] (fixes multi-seat sum inflation!)
    inc_bs = torch.zeros((B, N_SEATS_MAX), device=dev, dtype=torch.float32)
    if slots.has_turn and cm._turn_cols.numel() > 0:
        is_turn = (types == int(Ent.TURN)) & rel0_tok_ok
        t_seat = tok_player_seat[rel0_tok]
        t_ok = is_turn & (t_seat >= 0) & (t_seat < N_SEATS_MAX)
        t_b4 = torch.where(t_ok, rel0_b * N_SEATS_MAX + t_seat.clamp(0, N_SEATS_MAX - 1), sink_b4_rows)
        t_inc = raw[:, int(cm._turn_cols[0])].float().clamp_min(0.0)
        inc_bs = torch.zeros(B4 + sink_b4, device=dev, dtype=torch.float32).index_add(
            0, t_b4, t_inc
        )[:B4].view(B, N_SEATS_MAX)

    # Powers
    is_pow = (types == int(Ent.POWER)) & rel0_tok_ok
    pw_tok = torch.where(is_pow, rel0_tok, BT)
    pw_role = tok_role[pw_tok]
    pw_on_p = is_pow & (pw_role == 1)
    pw_on_e = is_pow & (pw_role == 2)
    pw_pid = torch.where(is_pow, raw[:, cm._pw_pid].long(), 0).clamp(0, cm.n_power_rows - 1)
    pw_amt = torch.where(is_pow, raw[:, cm._pw_amt].to(torch.int32), 0)

    # Doom & PUB_FOE_PASSIVE (enemy-side, seat-independent)
    doom_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
    is_doom_pw = is_pow & cm.power_is_doom_lethal[pw_pid] & rel0_tok_ok
    doom_tok.index_add_(0, torch.where(is_doom_pw, rel0_tok, sink_bt_rows), pw_amt.float().clamp_min(0.0))
    doom_per_row = doom_tok.index_select(0, tok_idx_read)

    stuck_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
    end_pass_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
    next_pass_tok = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
    if cm._has_pub_v2:
        is_pfoe = (types == int(Ent.PUB_FOE_PASSIVE)) & rel0_tok_ok
        stuck_tok.index_add_(0, torch.where(is_pfoe, rel0_tok, sink_bt_rows), raw[:, cm._pfoe_stuck].float().clamp_min(0.0))
        end_pass_tok.index_add_(0, torch.where(is_pfoe, rel0_tok, sink_bt_rows), raw[:, cm._pfoe_end_dmg].float().clamp_min(0.0))
        next_pass_tok.index_add_(0, torch.where(is_pfoe, rel0_tok, sink_bt_rows), raw[:, cm._pfoe_next_dmg].float().clamp_min(0.0))
    stuck_per_row = stuck_tok.index_select(0, tok_idx_read)
    end_pass_per_row = end_pass_tok.index_select(0, tok_idx_read)
    next_pass_per_row = next_pass_tok.index_select(0, tok_idx_read)

    is_en = is_enemy_alive
    doom_lethal = is_en & (doom_per_row > 0.0) & (doom_per_row >= cr_hp)
    n_doom_lethal_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
        0, torch.where(doom_lethal, b_tok, sink_b_rows), torch.ones(M, device=dev)
    )[:B]
    tot_stuck_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
        0, torch.where(is_en, b_tok, sink_b_rows), stuck_per_row
    )[:B]

    # Per-seat pets
    is_pet_alive_any = is_cr & (cr_kind == int(CreatureKind.PET)) & cr_seat_ok & cr_alive
    is_pet_alive_act = is_pet_alive_any & cr_in_act
    pet_hp_bs = torch.zeros(B4 + sink_b4, device=dev, dtype=torch.float32).index_add(
        0, torch.where(is_pet_alive_any, b_tok * N_SEATS_MAX + cr_seat_c, sink_b4_rows), cr_hp.clamp_min(0.0)
    )[:B4].view(B, N_SEATS_MAX)

    # ---- Per-seat Cards & Deck Density [B, 4, 32] ----
    is_card = (types == int(Ent.CARD)) & tok_ok
    c_id = torch.where(is_card, raw[:, cm._c_id].long(), 0).clamp(0, cm.n_card_rows - 1)
    c_zone = raw[:, cm._c_zone]
    c_seat = raw[:, cm._c_seat].long()
    c_seat_ok = (c_seat >= 0) & (c_seat < N_SEATS_MAX)
    c_seat_c = c_seat.clamp(0, N_SEATS_MAX - 1)
    c_in_act = c_seat_ok & act_bs_eff[b_tok, c_seat_c]
    c_cnt = raw[:, cm._c_cnt].float().clamp_min(1.0)
    c_hfl = raw[:, cm._c_hflags]
    c_in_hand_any = is_card & (c_zone == int(Zone.HAND)) & c_seat_ok
    c_in_hand_act = c_in_hand_any & c_in_act
    c_can_play_any = c_in_hand_any & ((c_hfl & int(HandFlag.CAN_PLAY)) != 0)
    c_can_play_act = c_in_hand_act & ((c_hfl & int(HandFlag.CAN_PLAY)) != 0)
    c_static = cm.card_mech[c_id] * is_card.float().unsqueeze(-1)

    in_deck_z = is_card & c_seat_ok & (c_zone == int(Zone.DECK))
    in_cmb_z = is_card & c_seat_ok & (c_zone >= int(Zone.HAND)) & (c_zone <= int(Zone.PLAY))
    c_b4 = b_tok * N_SEATS_MAX + c_seat_c
    has_cmb_cards_bs = (
        torch.zeros(B4 + sink_b4, device=dev, dtype=torch.float32)
        .index_add(0, torch.where(in_cmb_z, c_b4, sink_b4_rows), torch.ones(M, device=dev))[:B4]
        .view(B, N_SEATS_MAX)
        > 0.5
    )
    use_for_dens = torch.where(has_cmb_cards_bs[b_tok, c_seat_c], in_cmb_z, in_deck_z)
    dens_w = torch.where(use_for_dens, c_cnt, 0.0).unsqueeze(-1) * c_static
    deck_dens_bs = _symlog(
        torch.zeros((B4 + sink_b4, N_CLEAN_CARD_MECH), device=dev, dtype=torch.float32)
        .index_add(0, torch.where(use_for_dens, c_b4, sink_b4_rows), dens_w)[:B4]
        .view(B, N_SEATS_MAX, N_CLEAN_CARD_MECH)
    )
    n_shoot_playable_bs = (
        torch.zeros(B4 + sink_b4, device=dev, dtype=torch.float32)
        .index_add(0, torch.where(c_can_play_any, c_b4, sink_b4_rows), c_static[:, CC_FOOL_SHOOT])[:B4]
        .view(B, N_SEATS_MAX)
    )

    # ---- Per-seat Potions [B, 4] ----
    is_pot = (types == int(Ent.POTION)) & tok_ok
    pt_seat = raw[:, slots.pt_seat].long()
    pt_seat_ok = (pt_seat >= 0) & (pt_seat < N_SEATS_MAX)
    pt_seat_c = pt_seat.clamp(0, N_SEATS_MAX - 1)
    pt_in_act = pt_seat_ok & act_bs_eff[b_tok, pt_seat_c]
    p_owned_any = is_pot & (raw[:, slots.pt_zone] == int(ItemZone.OWNED)) & pt_seat_ok
    p_owned_act = p_owned_any & pt_in_act
    p_usable_any = p_owned_any & ((raw[:, slots.pt_flags] & int(PotionFlag.USABLE)) != 0)
    p_usable_act = p_owned_act & ((raw[:, slots.pt_flags] & int(PotionFlag.USABLE)) != 0)
    pt_b4 = b_tok * N_SEATS_MAX + pt_seat_c
    n_pot_owned_bs = (
        torch.zeros(B4 + sink_b4, device=dev, dtype=torch.float32)
        .index_add(0, torch.where(p_owned_any, pt_b4, sink_b4_rows), torch.ones(M, device=dev))[:B4]
        .view(B, N_SEATS_MAX)
    )
    n_pot_usable_bs = (
        torch.zeros(B4 + sink_b4, device=dev, dtype=torch.float32)
        .index_add(0, torch.where(p_usable_any, pt_b4, sink_b4_rows), torch.ones(M, device=dev))[:B4]
        .view(B, N_SEATS_MAX)
    )
    has_pot_offer_b = (
        torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_pot & (raw[:, cm._pt_zone] == int(ItemZone.OFFER)), b_tok, sink_b_rows), torch.ones(M, device=dev)
        )[:B]
        > 0.5
    )

    # ---- Per-seat Orbs [B, 4, 19] + exact DarkOrb lethal check ----
    is_orb_any = (types == int(Ent.ORB)) & tok_ok
    orb_seat = raw[:, slots.orb_seat].long()
    orb_seat_ok = is_orb_any & (orb_seat >= 0) & (orb_seat < N_SEATS_MAX)
    orb_b4_idx = torch.where(orb_seat_ok, b_tok * N_SEATS_MAX + orb_seat.clamp(0, N_SEATS_MAX - 1), sink_b4_rows)
    o_id = torch.where(orb_seat_ok, raw[:, slots.orb_id].long(), 0).clamp(0, slots.n_orb_rows - 1)
    o_pos = raw[:, slots.orb_pos]
    o_pas = raw[:, slots.orb_pas].float().clamp_min(0.0)
    o_evo = raw[:, slots.orb_evo].float().clamp_min(0.0)
    o_types = cm.orb_type_tbl[o_id]
    o_front_f = (o_pos == 0).float()
    o_front_evo = o_front_f * o_evo
    o_pos_i32 = o_pos.to(torch.int32)
    max_opos_b4 = torch.full((B4 + sink_b4,), -1, device=dev, dtype=torch.int32).scatter_reduce(
        0, orb_b4_idx, o_pos_i32, reduce="amax", include_self=True
    )[:B4]
    max_opos_tok = max_opos_b4[b_tok * N_SEATS_MAX + orb_seat.clamp(0, N_SEATS_MAX - 1)]
    o_last_evo = torch.where(orb_seat_ok & (o_pos_i32 == max_opos_tok) & (max_opos_tok >= 0), o_evo, 0.0)
    orb_vals = torch.cat(
        [
            torch.ones((M, 1), device=dev, dtype=torch.float32),
            o_types,
            torch.stack(
                [
                    o_types[:, 0] * o_pas,
                    o_types[:, 1] * o_pas,
                    o_types[:, 2] * o_evo,
                    o_types[:, 4] * o_pas,
                ],
                dim=1,
            ),
            o_types * o_front_f.unsqueeze(1),
            torch.stack(
                [
                    o_front_evo,
                    o_types[:, 2] * o_front_evo,
                    o_types[:, 0] * o_front_evo,
                    o_last_evo,
                ],
                dim=1,
            ),
        ],
        dim=1,
    )
    orb_bs = (
        torch.zeros((B4 + sink_b4, ORB_B_COLS), device=dev, dtype=torch.float32)
        .index_add(0, orb_b4_idx, orb_vals)[:B4]
        .view(B, N_SEATS_MAX, ORB_B_COLS)
    )

    n_orbs_bs = orb_bs[:, :, ORB_N]
    frost_pas_bs = orb_bs[:, :, ORB_FROST_PAS]
    light_pas_bs = orb_bs[:, :, ORB_LIGHT_PAS]
    dark_evo_tot_bs = orb_bs[:, :, ORB_DARK_EVO_TOT]
    glass_pas_bs = orb_bs[:, :, ORB_GLASS_PAS]
    front_is_frost_bs = orb_bs[:, :, ORB_FRONT_FROST].clamp(0.0, 1.0)
    front_is_light_bs = orb_bs[:, :, ORB_FRONT_LIGHT].clamp(0.0, 1.0)
    front_is_dark_bs = orb_bs[:, :, ORB_FRONT_DARK].clamp(0.0, 1.0)
    front_is_plas_bs = orb_bs[:, :, ORB_FRONT_PLAS].clamp(0.0, 1.0)
    front_is_glass_bs = orb_bs[:, :, ORB_FRONT_GLASS].clamp(0.0, 1.0)
    front_evo_bs = orb_bs[:, :, ORB_FRONT_EVO]
    front_dark_evo_bs = orb_bs[:, :, ORB_FRONT_DARK_EVO]
    front_frost_evo_bs = orb_bs[:, :, ORB_FRONT_FROST_EVO]
    last_orb_evo_bs = orb_bs[:, :, ORB_LAST_EVO]
    unique_orb_types_bs = (orb_bs[:, :, ORB_N_FROST : ORB_N_GLASS + 1] > 0.5).float().sum(dim=2)
    orbs_full_bs = (orb_cap_bs > 0.5) & (n_orbs_bs >= orb_cap_bs)
    overflow_evo_blk_bs = torch.where(orbs_full_bs, front_frost_evo_bs, 0.0)
    overflow_evo_eng_bs = (orbs_full_bs & (front_is_plas_bs > 0.5)).float()

    # Shared DarkOrb target (enemy-side) evaluated against each seat's own front_dark_evo_bs
    is_hit_en = is_en & cr_hit & (cr_hp > 0.0)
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
        0, torch.where(is_dark_tgt, b_tok, sink_b_rows), cr_block
    )[:B]

    on_dark_tgt = is_pow & (rel0_tok == first_weak_dest[rel0_b])
    on_dark_tgt_pos = on_dark_tgt & (pw_amt > 0)
    pw_mit_row = cm.power_mitig[pw_pid]
    dark_tgt_flags = torch.zeros((B + sink_b, 3), device=dev, dtype=torch.float32).index_add(
        0, torch.where(on_dark_tgt_pos, rel0_b, sink_b_rows), pw_mit_row[:, :3]
    )[:B]
    dark_tgt_intang = (dark_tgt_flags[:, PMIT_INTANGIBLE] > 0.5).unsqueeze(1)
    dark_tgt_buffer = (dark_tgt_flags[:, PMIT_BUFFER] > 0.5).unsqueeze(1)
    dark_tgt_slippery = (dark_tgt_flags[:, PMIT_SLIPPERY] > 0.5).unsqueeze(1)
    is_amt_cap_pw = (
        (on_dark_tgt_pos & (pw_mit_row[:, PMIT_HARD_TO_KILL] > 0.5))
        | (on_dark_tgt & (pw_amt >= 0) & (pw_mit_row[:, PMIT_HARDENED_SHELL] > 0.5))
    )
    dark_tgt_hp_cap = (
        torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32)
        .scatter_reduce(0, torch.where(is_amt_cap_pw, rel0_b, sink_b_rows), pw_amt.float().clamp_min(0.0), reduce="amin", include_self=True)[:B]
        .unsqueeze(1)
    )
    dark_dmg_bs = torch.where(dark_tgt_intang, front_dark_evo_bs.clamp_max(1.0), front_dark_evo_bs)
    dark_unblocked_bs = (dark_dmg_bs - dark_tgt_blk.unsqueeze(1)).clamp_min(0.0)
    dark_hp_lost_bs = torch.minimum(dark_unblocked_bs, dark_tgt_hp_cap)
    dark_hp_lost_bs = torch.where(dark_tgt_slippery, dark_hp_lost_bs.clamp_max(1.0), dark_hp_lost_bs)
    dark_hp_lost_bs = torch.where(dark_tgt_buffer, dark_hp_lost_bs.new_zeros(()), dark_hp_lost_bs)
    dark_can_kill_bs = (has_enemy_b.unsqueeze(1) & (front_dark_evo_bs > 0.0) & (dark_hp_lost_bs >= dark_tgt_hp.unsqueeze(1))).float()

    hp_loss_after_frost_bs = (inc_bs - seat_block_bs - frost_pas_bs).clamp_min(0.0)
    frost_saves_lethal_bs = ((inc_bs > seat_block_bs + seat_hp_bs) & (hp_loss_after_frost_bs < seat_hp_bs) & (frost_pas_bs > 0.0)).float()
    hp_loss_after_pet_bs = (inc_bs - seat_block_bs - pet_hp_bs).clamp_min(0.0)
    pet_saves_lethal_bs = ((inc_bs > seat_block_bs + seat_hp_bs) & (hp_loss_after_pet_bs < seat_hp_bs) & (pet_hp_bs > 0.0)).float()

    # ---- Per-seat Arrows & Melody [B, 4] ----
    is_arr_any = (types == int(Ent.ARROW)) & tok_ok
    arr_seat = raw[:, cm._arr_seat].long()
    arr_ok = is_arr_any & (arr_seat >= 0) & (arr_seat < N_SEATS_MAX)
    arr_st = raw[:, cm._arr_st]
    arr_cnts_bs = (
        torch.zeros((B4 + sink_b4, 3), device=dev, dtype=torch.float32)
        .index_add(
            0,
            torch.where(arr_ok, b_tok * N_SEATS_MAX + arr_seat.clamp(0, N_SEATS_MAX - 1), sink_b4_rows),
            torch.stack(
                [
                    (arr_st == cm._id_arr_avail).float(),
                    (arr_st == cm._id_arr_away).float(),
                    (arr_st == cm._id_arr_dest).float(),
                ],
                dim=1,
            ),
        )[:B4]
        .view(B, N_SEATS_MAX, 3)
    )
    arr_avail_bs = torch.maximum(arr_avail_s_bs, arr_cnts_bs[:, :, 0])
    arr_away_bs = arr_cnts_bs[:, :, 1]
    arr_dest_bs = arr_cnts_bs[:, :, 2]
    arr_tot_bs = (arr_avail_bs + arr_away_bs + arr_dest_bs).clamp_min(0.0)
    arr_bkt_bs = arr_avail_bs.to(torch.long).clamp(0, 9)
    shoot_gt_arr_bs = ((n_shoot_playable_bs > 0.5) & (n_shoot_playable_bs > arr_avail_bs)).float()
    mel_wah_bs = ((mel_bits_bs & 1) != 0).float()
    mel_cho_bs = ((mel_bits_bs & 2) != 0).float()
    mel_ki_bs = ((mel_bits_bs & 4) != 0).float()
    mel_cnt_bs = (mel_wah_bs + mel_cho_bs + mel_ki_bs) / 3.0

    # ---- Per-seat & Active-Symmetric Forecast [B, 4, 6] + [M, 8] ----
    if cm._has_forecast:
        is_fc = (types == int(Ent.FORECAST)) & rel0_tok_ok
        fc_dmgs_i16 = raw.index_select(1, fc_dmg_slots)  # [M, 4]
        fc_hits_i16 = raw[:, cm._fc_hits]
        fc_hits = fc_hits_i16.float().clamp_min(1.0)
        fc_prob = raw[:, cm._fc_prob].float().clamp(0.0, 10000.0) * 1e-4
        fc_ah = raw[:, cm._fc_ahead]
        fc_is_atk_s = is_fc.unsqueeze(1) & (fc_dmgs_i16 >= 0)  # [M, 4]
        fc_tot_s = torch.where(fc_is_atk_s, fc_dmgs_i16.float().clamp_min(0.0) * fc_hits.unsqueeze(1), 0.0)
        fc_exp_s = fc_tot_s * fc_prob.unsqueeze(1)
        fc_t1_s = fc_is_atk_s & (fc_ah.unsqueeze(1) == 1)
        fc_t2_s = fc_is_atk_s & (fc_ah.unsqueeze(1) == 2)
        fc_multi_s = fc_is_atk_s & (fc_hits_i16.unsqueeze(1) > 1)

        # Per-forecast-row symmetric features across targeted active seats
        act_fc = act_bs_eff[rel0_b]  # [M, 4]
        atk_act = fc_is_atk_s & act_fc
        fc_is_atk_sym = atk_act.any(dim=1)
        n_atk_act = atk_act.float().sum(dim=1).clamp_min(1.0)
        fc_tot_sym = torch.where(fc_is_atk_sym, (fc_tot_s * atk_act.float()).sum(dim=1) / n_atk_act, 0.0)
        fc_exp_sym = fc_tot_sym * fc_prob
        fc_multi_sym = fc_is_atk_sym & (fc_hits_i16 > 1)
        fc_feats = (
            torch.stack(
                [
                    _symlog(fc_exp_sym),
                    _symlog(fc_tot_sym),
                    fc_prob,
                    fc_multi_sym.float(),
                    (fc_ah == 1).float(),
                    (fc_ah == 2).float(),
                    (fc_exp_sym >= 15.0).float(),
                    (fc_tot_sym >= 25.0).float(),
                ],
                dim=1,
            )
            * is_fc.float().unsqueeze(-1)
        )

        # Per-seat forecast summary [B, 4, 6]
        fc_row_dst = torch.where(is_fc, rel0_b, sink_b_rows)
        exp_t1_bs = torch.zeros((B + sink_b, N_SEATS_MAX), device=dev, dtype=torch.float32).index_add(
            0, fc_row_dst, torch.where(fc_t1_s, fc_exp_s, 0.0)
        )[:B]
        exp_t2_bs = torch.zeros((B + sink_b, N_SEATS_MAX), device=dev, dtype=torch.float32).index_add(
            0, fc_row_dst, torch.where(fc_t2_s, fc_exp_s, 0.0)
        )[:B]
        multi_t1_bs = torch.zeros((B + sink_b, N_SEATS_MAX), device=dev, dtype=torch.float32).index_add(
            0, fc_row_dst, (fc_t1_s & fc_multi_s).float()
        )[:B]
        max_t1_bs = torch.zeros((B + sink_b, N_SEATS_MAX), device=dev, dtype=torch.float32).scatter_reduce(
            0,
            fc_row_dst.unsqueeze(1).expand(-1, N_SEATS_MAX),
            torch.where(fc_t1_s, fc_tot_s, 0.0),
            reduce="amax",
            include_self=True,
        )[:B]
        fc_g_bs = torch.stack(
            [
                _symlog(exp_t1_bs),
                _symlog(max_t1_bs),
                _symlog(exp_t2_bs),
                ((seat_hp_bs > 0.0) & (exp_t1_bs >= seat_hp_bs)).float(),
                ((seat_hp_bs > 0.0) & (exp_t1_bs >= 0.5 * seat_hp_bs)).float(),
                multi_t1_bs.clamp(0.0, 4.0) * 0.25,
            ],
            dim=2,
        )  # [B, 4, 6]
    else:
        fc_feats = torch.zeros((M, FORECAST_IN_DIM), device=dev, dtype=torch.float32)
        fc_g_bs = torch.zeros((B, N_SEATS_MAX, 6), device=dev, dtype=torch.float32)

    # ---- Per-seat 52-dim glob_res_bs [B, 4, 52] ----
    n_doom_exp = n_doom_lethal_b.unsqueeze(1).expand(B, N_SEATS_MAX)
    tot_stuck_exp = tot_stuck_b.unsqueeze(1).expand(B, N_SEATS_MAX)
    has_pot_offer_exp = has_pot_offer_b.float().unsqueeze(1).expand(B, N_SEATS_MAX)
    is_shop_exp = is_shop_b.unsqueeze(1).expand(B, N_SEATS_MAX)

    glob_res_bs = torch.cat(
        [
            torch.stack(
                [
                    # Orbs (22 dims)
                    orb_cap_bs * 0.1,
                    n_orbs_bs * 0.1,
                    (orb_cap_bs - n_orbs_bs).clamp_min(0.0) * 0.1,
                    orbs_full_bs.float(),
                    _symlog(frost_pas_bs),
                    _symlog(light_pas_bs),
                    _symlog(dark_evo_tot_bs),
                    _symlog(glass_pas_bs),
                    _symlog(front_evo_bs),
                    _symlog(front_dark_evo_bs),
                    _symlog(front_frost_evo_bs),
                    _symlog(last_orb_evo_bs),
                    _symlog(overflow_evo_blk_bs),
                    overflow_evo_eng_bs,
                    _symlog(hp_loss_after_frost_bs),
                    frost_saves_lethal_bs,
                    dark_can_kill_bs,
                    unique_orb_types_bs * 0.2,
                    front_is_frost_bs,
                    front_is_light_bs,
                    front_is_dark_bs,
                    front_is_plas_bs + front_is_glass_bs,
                    # Pets & Doom (6 dims)
                    (pet_hp_bs > 0.0).float(),
                    _symlog(pet_hp_bs),
                    _symlog(hp_loss_after_pet_bs),
                    pet_saves_lethal_bs,
                    (n_doom_exp > 0.5).float(),
                    n_doom_exp.clamp(0.0, 5.0) * 0.2,
                    # Fool Arrows & Melody (10 dims)
                    arr_tot_bs * 0.125,
                    arr_avail_bs * 0.125,
                    arr_away_bs * 0.125,
                    arr_dest_bs * 0.125,
                    (arr_avail_bs / arr_tot_bs.clamp_min(1.0)).clamp(0.0, 1.0),
                    (tot_stuck_exp / 8.0).clamp(0.0, 2.0),
                    shoot_gt_arr_bs,
                    mel_wah_bs,
                    mel_cho_bs,
                    mel_ki_bs,
                    # Regent Stars & Potions / Shop (8 dims)
                    mel_cnt_bs,
                    _symlog(stars_bs),
                    _symlog(stars_g_bs),
                    (n_pot_owned_bs / pot_slots_bs.clamp_min(1.0)).clamp(0.0, 1.0),
                    ((pot_slots_bs > 0.0) & (n_pot_owned_bs >= pot_slots_bs)).float(),
                    n_pot_usable_bs * 0.2,
                    has_pot_offer_exp,
                    is_shop_exp,
                ],
                dim=2,
            ),
            fc_g_bs,
        ],
        dim=2,
    )  # [B, 4, 52]

    own_inc_lethal_bs = ((seat_hp_bs > 0.0) & (inc_bs > seat_block_bs + seat_hp_bs)).float()
    seat_extra_bs = torch.stack(
        [
            act_bs.float(),
            _symlog(inc_bs),
            own_inc_lethal_bs,
            _symlog(seat_gold_bs * 0.1),
        ],
        dim=2,
    )  # [B, 4, 4]
    seat_mech_bs = torch.cat([glob_res_bs, deck_dens_bs, seat_extra_bs], dim=2)  # [B, 4, 88]

    return {
        "dev": dev,
        "BT": BT,
        "M": M,
        "sink_b": sink_b,
        "sink_bt": sink_bt,
        "sink_b_rows": sink_b_rows,
        "sink_bt_rows": sink_bt_rows,
        "tok_ok": tok_ok,
        "b_tok": b_tok,
        "tok_idx_read": tok_idx_read,
        "act_bs_eff": act_bs_eff,
        "act_w_bs": act_w_bs,
        "seat_gold_sym": (seat_gold_bs * act_w_bs).sum(dim=1),
        "rem_price_b": rem_price_b,
        "is_pow": is_pow,
        "pw_on_p": pw_on_p,
        "pw_on_e": pw_on_e,
        "pw_pid": pw_pid,
        "pw_amt": pw_amt,
        "is_card": is_card,
        "c_zone": c_zone,
        "c_static": c_static,
        "c_in_hand_act": c_in_hand_act,
        "c_can_play_act": c_can_play_act,
        "is_pot": is_pot,
        "p_owned_act": p_owned_act,
        "p_usable_act": p_usable_act,
        "is_cr": is_cr,
        "is_en": is_en,
        "cr_hp": cr_hp,
        "cr_block": cr_block,
        "is_pet_alive_act": is_pet_alive_act,
        "doom_per_row": doom_per_row,
        "doom_lethal": doom_lethal,
        "stuck_per_row": stuck_per_row,
        "end_pass_per_row": end_pass_per_row,
        "next_pass_per_row": next_pass_per_row,
        "fc_feats": fc_feats,
        "glob_res_bs": glob_res_bs,
        "arr_bkt_bs": arr_bkt_bs,
        "mel_bits_bs": mel_bits_bs,
        "deck_dens_bs": deck_dens_bs,
        "seat_mech_bs": seat_mech_bs,
    }


def forward_symmetric_clean_mech(
    cm: CleanGeneralMech,
    fc_dmg_slots: Tensor,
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
    state_out: dict[str, Any] | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Seat-permutation-symmetric forward pass for `CleanGeneralMech`.

    Eliminates lowest-active-seat bias on multi-seat open combat while staying
    mathematically identical to vanilla `CleanGeneralMech` on solo and OOC frames.
    """
    with torch.no_grad():
        st = _compute_per_seat_mech_state(cm, fc_dmg_slots, types, raw, rel, dest, B, T)
        if state_out is not None:
            state_out["seat_mech_bs"] = st["seat_mech_bs"]
        dev = st["dev"]
        BT = st["BT"]
        M = st["M"]
        sink_b = st["sink_b"]
        sink_bt = st["sink_bt"]
        sink_b_rows = st["sink_b_rows"]
        sink_bt_rows = st["sink_bt_rows"]
        tok_ok = st["tok_ok"]
        b_tok = st["b_tok"]
        tok_idx_read = st["tok_idx_read"]
        slots = cm._mech_slots
        act_bs_eff = st["act_bs_eff"]

        # ---- 1. PowerMech ----
        is_pow = st["is_pow"]
        pw_pid = st["pw_pid"]
        pw_amt = st["pw_amt"]
        pw_bkt = torch.where(pw_amt < -4, 0, torch.where(pw_amt > 16, 22, (pw_amt + 5).clamp(1, 21)))
        pw_bkt = torch.where(is_pow, pw_bkt, 5).long()
        is_pow_f = is_pow.float().unsqueeze(-1)
        pw_m = cm.power_mech[pw_pid] * is_pow_f
        pw_flags = (
            torch.stack([pw_amt == 0, pw_amt == 1, pw_amt == 2, pw_amt < 0, st["pw_on_p"], st["pw_on_e"]], dim=1).float()
            * is_pow_f
        )

        # ---- 2. VarMech ----
        is_var = types == int(Ent.VAR)
        v_vid = torch.where(is_var, raw[:, cm._v_vid].long(), 0).clamp(0, cm.n_var_rows - 1)
        v_sh = torch.where(is_var, raw[:, cm._v_shown].to(torch.int32), 0)
        v_bs = torch.where(is_var, raw[:, cm._v_base].to(torch.int32), 0)
        v_fl = torch.where(is_var, raw[:, cm._v_flags].to(torch.int32), 0)
        v_bkt = torch.where(v_sh < 0, 18, torch.where(v_sh > 16, 17, v_sh.clamp(0, 16)))
        v_bkt = torch.where(is_var, v_bkt, 0).long()
        is_var_f = is_var.float().unsqueeze(-1)
        v_flags = (
            torch.stack(
                [
                    cm.var_is_calc[v_vid],
                    ((v_fl & 1) != 0).float(),
                    ((v_fl & 4) != 0).float(),
                    (v_sh > v_bs).float(),
                    (v_sh < v_bs).float(),
                    (v_sh != 0).float(),
                ],
                dim=1,
            )
            * is_var_f
        )

        # ---- 3. CardMech (all active seats' hand cards recognized symmetrically) ----
        is_card = st["is_card"]
        c_zone = st["c_zone"]
        c_live = (
            torch.stack(
                [
                    st["c_in_hand_act"].float(),
                    st["c_can_play_act"].float(),
                    (c_zone == int(Zone.DECK)).float(),
                    (c_zone == int(Zone.OFFER)).float(),
                ],
                dim=1,
            )
            * is_card.float().unsqueeze(-1)
        )
        card_feat = torch.cat([st["c_static"], c_live], dim=1)

        # ---- 4. RelicMech (all active seats' owned relics recognized symmetrically) ----
        is_rel = types == int(Ent.RELIC)
        r_seat = raw[:, slots.r_seat].long()
        r_seat_ok = (r_seat >= 0) & (r_seat < N_SEATS_MAX)
        is_rel_own = (
            is_rel
            & tok_ok
            & (raw[:, slots.r_zone] == int(ItemZone.OWNED))
            & r_seat_ok
            & act_bs_eff[b_tok, r_seat.clamp(0, N_SEATS_MAX - 1)]
            & ((raw[:, slots.r_flags] & int(RelicFlag.USED_UP)) == 0)
        )
        r_id = torch.where(is_rel, raw[:, cm._r_rid].long(), 0).clamp(0, cm.n_relic_rows - 1)
        r_cnt = raw[:, cm._r_cnt].float()
        r_fl = raw[:, cm._r_flags]
        r_th = cm.relic_thresh[r_id].float()
        r_has_th = r_th > 0.0
        r_rem = torch.where(r_has_th & (r_cnt >= 0.0), (r_th - r_cnt).clamp(-5.0, 20.0), 0.0)
        r_live = (
            torch.stack(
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
                    is_rel_own.float(),
                ],
                dim=1,
            )
            * is_rel.float().unsqueeze(-1)
        )
        relic_feat = torch.cat([cm.relic_mech[r_id] * is_rel.float().unsqueeze(-1), r_live], dim=1)

        # ---- 5. PotionMech (all active seats' potions recognized symmetrically) ----
        is_pot = st["is_pot"]
        pt_id = torch.where(is_pot, raw[:, cm._pt_id].long(), 0).clamp(0, cm.n_potion_rows - 1)
        pt_fl = raw[:, cm._pt_flags]
        pt_live = (
            torch.stack(
                [
                    st["p_owned_act"].float(),
                    st["p_usable_act"].float(),
                    ((pt_fl & int(PotionFlag.DISCARDABLE)) != 0).float(),
                    (is_pot & (raw[:, cm._pt_zone] == int(ItemZone.OFFER))).float(),
                ],
                dim=1,
            )
            * is_pot.float().unsqueeze(-1)
        )
        potion_feat = torch.cat([cm.potion_mech[pt_id] * is_pot.float().unsqueeze(-1), pt_live], dim=1)

        # ---- 6. CreatureMech (all active seats' pets recognized symmetrically) ----
        is_cr = st["is_cr"]
        is_en = st["is_en"]
        cr_hp = st["cr_hp"]
        cr_blk = st["cr_block"]
        cr_maxhp = raw[:, cm._cr_maxhp].float().clamp_min(1.0)
        cr_poison = raw[:, cm._cr_poison].float().clamp_min(0.0)
        is_pet_alive = st["is_pet_alive_act"]
        doom_per_row = st["doom_per_row"]
        end_pass_per_row = st["end_pass_per_row"]
        next_pass_per_row = st["next_pass_per_row"]
        poison_lethal = is_en & (cr_poison > 0.0) & (cr_poison >= cr_hp)
        end_pass_lethal = is_en & (end_pass_per_row > 0.0) & (end_pass_per_row >= (cr_hp + cr_blk))
        next_pass_lethal = is_en & (next_pass_per_row > 0.0) & (next_pass_per_row >= cr_hp)
        cr_feat = (
            torch.stack(
                [
                    is_pet_alive.float(),
                    _symlog(torch.where(is_pet_alive, cr_hp, 0.0)),
                    torch.where(is_en & (cr_hp > 0.0), (doom_per_row / cr_hp.clamp_min(1.0)).clamp(0.0, 2.0), 0.0),
                    st["doom_lethal"].float(),
                    poison_lethal.float(),
                    end_pass_lethal.float(),
                    next_pass_lethal.float(),
                    (st["stuck_per_row"] / 6.0).clamp(0.0, 2.0),
                    (cr_hp / cr_maxhp).clamp(0.0, 1.0),
                ],
                dim=1,
            )
            * is_cr.float().unsqueeze(-1)
        )

        # ---- 7. Exact 16-Step Map DAG Path DP (seat-independent; identical to CleanGeneralMech) ----
        dp_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        is_mn = (types == int(Ent.MAP_NODE)) & tok_ok
        mn_pt = torch.where(is_mn, raw[:, cm._mn_type].long(), 0).clamp(0, cm._n_mp_rows - 1)
        mn_st = raw[:, cm._mn_state]
        mn_fl = raw[:, cm._mn_flags]
        mn_types = cm.mp_type_tbl[mn_pt]
        mn_is_qu = ((mn_fl & int(MapNodeFlag.QUEST)) != 0).to(dp_dtype).unsqueeze(1)
        mn_is_rc = (mn_st == int(MapNodeState.REACHABLE)).to(dp_dtype).unsqueeze(1)
        mn_is_cu_b = mn_st == int(MapNodeState.CURRENT)
        mn_is_cu = mn_is_cu_b.to(dp_dtype).unsqueeze(1)

        mn_pack = torch.cat(
            [
                torch.ones((M, 1), device=dev, dtype=dp_dtype),
                mn_types[:, 0:4].to(dp_dtype),
                mn_is_qu,
                mn_types[:, 4:5].to(dp_dtype),
                mn_is_rc,
                mn_is_cu,
            ],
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
        if has_map_nodes:
            for _ in range(MAP_DP_STEPS):
                c_all[:BT].zero_()
                c_all.scatter_reduce_(0, eu12, dp.index_select(0, ev), reduce="amax", include_self=True)
                torch.addcmul(bias, c_all[:BT], mult, out=c_all[:BT])
                c_all[:BT].clamp_(lo, hi)
                dp, c_all = c_all, dp

        dp_ti = dp.index_select(0, tok_idx_read).float()
        t_is_mn_full = t_pack[:, 0] > 0.5
        dp_min_el_ti = torch.where(t_is_mn_full[tok_idx_read], BIG - dp_ti[:, 7], 0.0)
        d_el_r, d_re_r, d_sh_r, d_qu_r = BIG - dp_ti[:, 8], BIG - dp_ti[:, 9], BIG - dp_ti[:, 10], BIG - dp_ti[:, 11]
        d_el_ok, d_re_ok, d_sh_ok, d_qu_ok = d_el_r < BIG - 0.5, d_re_r < BIG - 0.5, d_sh_r < BIG - 0.5, d_qu_r < BIG - 0.5
        is_reach_row = is_mn & (mn_st == int(MapNodeState.REACHABLE))
        needs_flight = (is_reach_row & has_curr_any[b_tok] & (~direct_from_curr.index_select(0, tok_idx_read))).float()
        map_dp_feat = (
            torch.stack(
                [
                    (dp_ti[:, 0] * 0.25).clamp(0.0, 2.0),
                    (dp_min_el_ti * 0.25).clamp(0.0, 2.0),
                    (dp_ti[:, 1] * 0.25).clamp(0.0, 2.0),
                    (dp_ti[:, 2] * 0.25).clamp(0.0, 2.0),
                    (dp_ti[:, 3] * 0.15).clamp(0.0, 2.0),
                    (dp_ti[:, 4] * 0.5).clamp(0.0, 2.0),
                    (dp_ti[:, 5] * 0.1).clamp(0.0, 2.0),
                    torch.where(d_el_ok, d_el_r * 0.1, 0.0),
                    d_el_ok.float(),
                    torch.where(d_re_ok, d_re_r * 0.1, 0.0),
                    d_re_ok.float(),
                    torch.where(d_sh_ok, d_sh_r * 0.1, 0.0),
                    torch.where(d_qu_ok, d_qu_r * 0.1, 0.0),
                    d_qu_ok.float(),
                    dp_ti[:, 6],
                    needs_flight,
                ],
                dim=1,
            )
            * is_mn.float().unsqueeze(-1)
        )

        # ---- 8. OptionMech (Shop budget + EventOption tags) ----
        is_opt = (types == int(Ent.OPTION)) & tok_ok
        op_kind = raw[:, cm._op_kind]
        is_ev_opt = is_opt & (op_kind == int(OptionKind.EVENT_OPTION))
        is_sh_opt = is_opt & (op_kind == int(OptionKind.SHOP_ENTRY))
        op_key = torch.where(is_ev_opt, raw[:, cm._op_key].long() - cm._ev_opt_off, 0).clamp(0, cm.n_event_opt_rows - 1)
        ev_m = cm.event_opt_mech[op_key] * is_ev_opt.float().unsqueeze(-1)
        op_price = raw[:, cm._op_price].float().clamp_min(0.0)
        op_fl = raw[:, cm._op_flags]
        gold_row = st["seat_gold_sym"][b_tok]
        rem_p_row = st["rem_price_b"][b_tok]
        sh_budget = (
            torch.stack(
                [
                    _symlog((gold_row - op_price).clamp_min(0.0)),
                    (op_price / gold_row.clamp_min(1.0)).clamp(0.0, 2.0),
                    (gold_row >= op_price + rem_p_row).float(),
                    ((op_fl & int(OptionFlag.AFFORDABLE)) != 0).float(),
                    ((op_fl & int(OptionFlag.ON_SALE)) != 0).float(),
                    ((op_fl & int(OptionFlag.LETHAL)) != 0).float(),
                ],
                dim=1,
            )
            * torch.where(is_sh_opt | is_ev_opt, 1.0, 0.0).unsqueeze(-1)
        )
        option_feat = torch.cat([ev_m, sh_budget], dim=1)

    # ---- Differentiable projections through CleanGeneralMech's pretrained layers ----
    pw_in = torch.cat(
        [
            pw_m.to(out_dtype),
            cm.pw_amt_emb(pw_bkt).to(out_dtype) * is_pow_f.to(out_dtype),
            pw_flags.to(out_dtype),
        ],
        dim=1,
    )
    var_in_t = torch.cat(
        [cm.var_val_emb(v_bkt).to(out_dtype) * is_var_f.to(out_dtype), v_flags.to(out_dtype)],
        dim=1,
    )
    ent_delta = cm.project_entity_features(
        pw_in,
        var_in_t,
        card_feat,
        relic_feat,
        potion_feat,
        cr_feat,
        st["fc_feats"] if has_forecast else None,
        map_dp_feat if has_map_nodes else None,
        option_feat if has_options else None,
        out_dtype,
    )

    # Uniform average over all active seats -> 100% invariant to seat permutation!
    g_in_bs = torch.cat(
        [
            st["glob_res_bs"].to(out_dtype),
            cm.arrow_emb(st["arr_bkt_bs"]).to(out_dtype),
            cm.melody_emb(st["mel_bits_bs"].long()).to(out_dtype),
            st["deck_dens_bs"].to(out_dtype),
        ],
        dim=2,
    )  # [B, 4, 100]
    w_bs = st["act_w_bs"].to(out_dtype).unsqueeze(-1)  # [B, 4, 1]
    g_in_sym = (g_in_bs * w_bs).sum(dim=1)  # [B, 100]
    return ent_delta, cm.global_in(g_in_sym), cm.global_post(g_in_sym)


class TeamFeaturesModule(nn.Module):
    """Strictly zero-initialized trainable multiplayer feature module (`net.team_features`)."""

    _fc_dmg_slots: Tensor

    def __init__(self, layout: TokenLayout, dim: int, *, aux_id_pos: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self._aux_id_pos = int(aux_id_pos)

        # Raw column slots resolved strictly via TokenLayout
        self._g_kind_slot = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_n_seats_slot = layout.slot(Ent.GLOBAL, G.N_SEATS)
        self._dec_act_seat_slot = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._seat_id_slot = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._seat_acts_slot = layout.slot(Ent.SEAT, "acts")
        self._seat_hp_slot = layout.slot(Ent.SEAT, SeatCol.HP)
        self._seat_max_hp_slot = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
        self._seat_alive_slot = layout.slot(Ent.SEAT, SeatCol.ALIVE)
        self._opt_kind_slot = layout.slot(Ent.OPTION, OptionCol.KIND)
        self._opt_flags_slot = layout.slot(Ent.OPTION, OptionCol.FLAGS)
        self._a_verb_slot = layout.slot(Ent.ACTION, ActionCol.VERB)
        self._a_seat_slot = layout.slot(Ent.ACTION, ActionCol.SEAT)
        self._a_aux_slot = layout.slot(Ent.ACTION, ActionCol.AUX)

        if layout.forecast and Ent.FORECAST in layout.slot_cols:
            fc_slots = [layout.slot(Ent.FORECAST, ForecastCol.DMG_SEAT0 + s) for s in range(N_SEATS_MAX)]
        else:
            fc_slots = [0, 0, 0, 0]
        self.register_buffer("_fc_dmg_slots", torch.tensor(fc_slots, dtype=torch.long), persistent=False)

        # 1. Player Screen (SEAT_SCREEN0..3)
        self.seat_screen_emb = nn.Embedding(SEAT_SCREEN_VOCAB, dim, padding_idx=0)
        self.seat_screen_rel_proj = nn.Linear(SEAT_SCREEN_REL_DIM, dim, bias=False)

        # 2. Treasure / Option Specific Voter Identity + Voter-Seat Binding
        self.opt_vote_proj = nn.Linear(OPT_VOTE_DIM, dim, bias=False)
        self.voter_seat_to_opt = nn.Linear(dim, dim, bias=False)

        # 3. Dedicated MEND Target Features (after AUX CrystalSphereToolType collision strip)
        self.mend_act_emb = nn.Parameter(torch.zeros(dim))
        self.mend_tgt_proj = nn.Linear(MEND_TGT_DIM, dim, bias=False)

        # 4. Per-Seat Mechanism Summary on every Ent.SEAT token
        self.seat_mech_proj = nn.Linear(SEAT_MECH_DIM, dim, bias=False)

        self.zero_init()

    @torch.no_grad()
    def zero_init(self) -> None:
        for p in self.parameters():
            p.zero_()

    def mask_non_crystal_action_aux(self, dec_types: Tensor, raw: Tensor, ids: Tensor) -> Tensor:
        """Zero out `ActionCol.AUX` id lookup for all verbs except `Verb.CRYSTAL_CLICK`.

        Prevents REST `MEND` actions (whose `ActionCol.AUX` stores target seat 0..3) from
        colliding with `enum:CrystalSphereToolType` (`<UNK>`, `None`, `Small`).
        """
        if self._aux_id_pos < 0:
            return ids
        is_bad_aux = (
            (dec_types == int(Ent.ACTION))
            & (raw[:, self._a_verb_slot] != int(Verb.CRYSTAL_CLICK))
            & (raw[:, self._a_aux_slot] > 0)
        )
        col_m = (torch.arange(ids.shape[1], device=ids.device) == self._aux_id_pos).unsqueeze(0)
        return torch.where(is_bad_aux.unsqueeze(-1) & col_m, torch.zeros_like(ids), ids)

    def extra_entity_delta(
        self,
        clean_mech: CleanGeneralMech | None,
        batch: dict[str, Any],
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        x: Tensor,
        *,
        seat_mech_bs: Tensor | None = None,
    ) -> Tensor:
        """Hook 1 (shared by Dense & Packed): SEAT_SCREEN, MEND target features, and per-seat mech."""
        tok_mask = batch["tok_mask"]
        B, T = tok_mask.shape
        BT = B * T
        M = types.shape[0]
        dev = x.device
        dtype = x.dtype

        with torch.no_grad():
            tok_ok = dest < BT
            b_tok = (dest // T).clamp(0, B - 1)
            sink_b = MECH_SINK_B if dev.type == "cuda" else 1
            sink_bt = MECH_SINK_BT if dev.type == "cuda" else 1
            row_id = torch.arange(M, device=dev)
            sink_b_rows = B + (row_id & (sink_b - 1))
            sink_bt_rows = (BT + 1) + (row_id & (sink_bt - 1))

            # Per-sample global kind & n_seats
            is_glob = (types == int(Ent.GLOBAL)) & tok_ok
            g_b_dst = torch.where(is_glob, b_tok, sink_b_rows)
            g_kind_b = torch.zeros(B + sink_b, device=dev, dtype=torch.long).index_add(
                0, g_b_dst, raw[:, self._g_kind_slot].long()
            )[:B]
            n_seats_b = torch.zeros(B + sink_b, device=dev, dtype=torch.long).index_add(
                0, g_b_dst, raw[:, self._g_n_seats_slot].long()
            )[:B]
            is_mp_b = n_seats_b > 1

            # --- 1. SEAT_SCREEN0..3 on Ent.SEAT rows (multiplayer gated for exact solo preservation) ---
            is_seat = (types == int(Ent.SEAT)) & tok_ok
            g_kind_row = g_kind_b[b_tok]
            is_seat_mp = is_seat & is_mp_b[b_tok]
            scr = torch.where(
                is_seat_mp,
                (raw[:, self._seat_acts_slot].long() >> 1) & 15,
                torch.zeros(M, device=dev, dtype=torch.long),
            )
            scr_rel = (
                torch.stack(
                    [
                        (scr > 0).float(),
                        ((scr > 0) & (scr == g_kind_row)).float(),
                        ((scr > 0) & (scr != g_kind_row)).float(),
                    ],
                    dim=1,
                )
                * is_seat_mp.float().unsqueeze(-1)
            )

            # --- 2. MEND target features on Ent.ACTION rows targeting Ent.SEAT ---
            tok_is_seat = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.bool)
            tok_is_seat.scatter_(0, torch.where(is_seat, dest, sink_bt_rows), True)

            seat_hp = raw[:, self._seat_hp_slot].float().clamp_min(0.0)
            seat_mhp = raw[:, self._seat_max_hp_slot].float().clamp_min(1.0)
            seat_alive = raw[:, self._seat_alive_slot] > 0
            seat_id_tok = raw[:, self._seat_id_slot].long()

            tok_hp = torch.zeros(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
            tok_mhp = torch.ones(BT + 1 + sink_bt, device=dev, dtype=torch.float32)
            tok_seat_id = torch.full((BT + 1 + sink_bt,), -1, device=dev, dtype=torch.long)
            seat_dst = torch.where(is_seat, dest, sink_bt_rows)
            tok_hp.scatter_(0, seat_dst, seat_hp)
            tok_mhp.scatter_(0, seat_dst, seat_mhp)
            tok_seat_id.scatter_(0, seat_dst, seat_id_tok)

            # Per-(b, seat) HP ratio [B, 4] for lowest-HP-ally & actor-HP comparison
            B4 = B * N_SEATS_MAX
            sink_b4 = MECH_SINK_B if dev.type == "cuda" else 1
            sink_b4_rows = B4 + (row_id & (sink_b4 - 1))
            s_ok = is_seat & (seat_id_tok >= 0) & (seat_id_tok < N_SEATS_MAX)
            s_b4 = torch.where(s_ok, b_tok * N_SEATS_MAX + seat_id_tok.clamp(0, N_SEATS_MAX - 1), sink_b4_rows)
            hp_ratio_row = (seat_hp / seat_mhp).clamp(0.0, 1.0)
            seat_hp_ratio_bs = torch.full((B4 + sink_b4,), 2.0, device=dev, dtype=torch.float32)
            seat_hp_ratio_bs.scatter_(0, torch.where(s_ok & seat_alive, s_b4, sink_b4_rows), hp_ratio_row)
            seat_hp_ratio_bs = seat_hp_ratio_bs[:B4].view(B, N_SEATS_MAX)  # 2.0 for absent/dead seats

            tgt_tok = rel[:, 1]
            tgt_ok = (tgt_tok >= 0) & (tgt_tok < BT)
            safe_tgt = torch.where(tgt_ok, tgt_tok, BT)
            act_seat_tok = rel[:, 2]
            act_seat_ok = (act_seat_tok >= 0) & (act_seat_tok < BT)
            safe_act = torch.where(act_seat_ok, act_seat_tok, BT)

            is_mend = (
                (types == int(Ent.ACTION))
                & (raw[:, self._a_verb_slot] == int(Verb.CHOOSE_OPTION))
                & tgt_ok
                & tok_is_seat[safe_tgt]
            )
            mend_b = (safe_tgt // T).clamp(0, B - 1)
            a_seat_num = raw[:, self._a_seat_slot].long()
            a_seat_c = a_seat_num.clamp(0, N_SEATS_MAX - 1)
            # Compute minimum alive ally HP ratio excluding the acting seat
            s_grid = torch.arange(N_SEATS_MAX, device=dev).unsqueeze(0)  # [1, 4]
            ally_ratios = torch.where(
                s_grid == a_seat_c.unsqueeze(1),
                torch.full((M, N_SEATS_MAX), 2.0, device=dev, dtype=torch.float32),
                seat_hp_ratio_bs[mend_b],
            )
            min_ally_hp_ratio = ally_ratios.amin(dim=1).clamp(0.0, 1.0)

            m_hp = tok_hp[safe_tgt]
            m_mhp = tok_mhp[safe_tgt].clamp_min(1.0)
            m_hp_ratio = (m_hp / m_mhp).clamp(0.0, 1.0)
            m_missing = (m_mhp - m_hp).clamp_min(0.0)
            m_missing_ratio = (m_missing / m_mhp).clamp(0.0, 1.0)
            heal_cap = 0.30 * m_mhp
            m_eff_heal_ratio = (torch.minimum(heal_cap, m_missing) / m_mhp).clamp(0.0, 1.0)
            m_overheal_ratio = ((heal_cap - m_missing).clamp_min(0.0) / heal_cap.clamp_min(1.0)).clamp(0.0, 1.0)
            m_is_lowest = (m_hp_ratio <= min_ally_hp_ratio + 1e-4).float()
            m_is_full = (m_hp >= m_mhp).float()
            actor_hp_ratio = torch.where(
                act_seat_ok,
                (tok_hp[safe_act] / tok_mhp[safe_act].clamp_min(1.0)).clamp(0.0, 1.0),
                torch.ones(M, device=dev, dtype=torch.float32),
            )
            hp_gap = (actor_hp_ratio - m_hp_ratio).clamp(-1.0, 1.0)
            is_mend_f = is_mend.float().unsqueeze(-1)
            mend_feats = (
                torch.stack(
                    [
                        m_hp_ratio,
                        m_missing_ratio,
                        m_eff_heal_ratio,
                        m_overheal_ratio,
                        m_is_lowest,
                        m_is_full,
                        actor_hp_ratio,
                        hp_gap,
                    ],
                    dim=1,
                )
                * is_mend_f
            )

            # --- 3. Per-seat mechanism summary on every Ent.SEAT row (multiplayer only) ---
            seat_mech_row: Tensor | None = None
            if clean_mech is not None:
                if seat_mech_bs is None:
                    st = _compute_per_seat_mech_state(clean_mech, self._fc_dmg_slots, types, raw, rel, dest, B, T)
                    seat_mech_bs = st["seat_mech_bs"]  # [B, 4, 88]
                s_mp_ok = s_ok & is_mp_b[b_tok]
                seat_mech_row = seat_mech_bs[b_tok, seat_id_tok.clamp(0, N_SEATS_MAX - 1)] * s_mp_ok.float().unsqueeze(-1)

        delta = (
            self.seat_screen_emb(scr).to(dtype)
            + self.seat_screen_rel_proj(scr_rel.to(dtype)).to(dtype)
            + is_mend_f.to(dtype) * self.mend_act_emb.to(dtype).unsqueeze(0)
            + self.mend_tgt_proj(mend_feats.to(dtype)).to(dtype)
        )
        if seat_mech_row is not None:
            delta = delta + self.seat_mech_proj(seat_mech_row.to(dtype)).to(dtype)
        return delta

    def extra_token_delta(
        self,
        batch: dict[str, Any],
        P_tok: Tensor,
        tok_types: Tensor,
        tok_raw: Tensor,
        g_idx: Tensor,
        B: int,
        T: int,
        *,
        has_options: bool = True,
    ) -> Tensor | None:
        """Hook 2 (shared by Dense & Packed): Treasure / Option specific voter identity & seat binding."""
        if not has_options:
            return None
        BT = B * T
        d = P_tok.shape[1]
        dev = P_tok.device
        dtype = P_tok.dtype

        with torch.no_grad():
            b_tok = torch.arange(BT, device=dev) // T
            n_seats_b = tok_raw[g_idx, self._g_n_seats_slot].long()  # [B]
            is_mp_b = n_seats_b > 1

            # Acting seat per sample from Ent.DECISION (in [0..3] for OOC/prompts, -1 in open combat)
            is_dec = tok_types == int(Ent.DECISION)
            dec_bt = is_dec.view(B, T)
            has_dec = dec_bt.any(dim=1)
            act_seat_raw = torch.where(is_dec, tok_raw[:, self._dec_act_seat_slot].long(), 0).view(B, T).sum(dim=1)
            acting_seat_b = torch.where(has_dec, act_seat_raw, torch.full_like(act_seat_raw, -1))

            # Seat token scatter indices for [B, 4, d] seat representation table
            is_seat = tok_types == int(Ent.SEAT)
            seat_id = tok_raw[:, self._seat_id_slot].long()
            seat_ok = is_seat & (seat_id >= 0) & (seat_id < N_SEATS_MAX)
            seat_slot = torch.where(seat_ok, b_tok * N_SEATS_MAX + seat_id.clamp(0, N_SEATS_MAX - 1), B * N_SEATS_MAX)

            # Option voter bitmask decoding (OptionCol.FLAGS bits 7..10 -> VOTE_SEAT0..3)
            is_opt = (tok_types == int(Ent.OPTION)) & is_mp_b[b_tok]
            o_flags = tok_raw[:, self._opt_flags_slot].long()
            o_kind = tok_raw[:, self._opt_kind_slot].long()
            vbits = (o_flags >> 7) & 15

            s_idx = torch.arange(N_SEATS_MAX, device=dev).unsqueeze(0)  # [1, 4]
            ns_tok = n_seats_b[b_tok]  # [BT]
            valid_s = s_idx < ns_tok.unsqueeze(1)  # [BT, 4]
            v_abs = (((vbits.unsqueeze(1) >> s_idx) & 1) != 0) & valid_s & is_opt.unsqueeze(1)  # [BT, 4]

            act_tok = acting_seat_b[b_tok]  # [BT]
            is_self_s = (s_idx == act_tok.unsqueeze(1)) & (act_tok.unsqueeze(1) >= 0)
            v_self = (v_abs & is_self_s).any(dim=1).float()
            v_other_mask = v_abs & (~is_self_s)
            other_cnt = v_other_mask.float().sum(dim=1)
            any_other = (other_cnt > 0.5).float()
            tot_cnt = v_abs.float().sum(dim=1)
            tot_frac = tot_cnt / ns_tok.float().clamp_min(1.0)

            is_tr = is_opt & (o_kind == int(OptionKind.TREASURE_RELIC))
            tr_other_voted = is_tr.float() * any_other
            tr_unvoted = is_tr & (other_cnt < 0.5)
            has_unvoted_tr_b = tr_unvoted.view(B, T).any(dim=1)
            tr_unvoted_exists = is_tr.float() * has_unvoted_tr_b[b_tok].float()
            tr_coll_avoidable = tr_other_voted * tr_unvoted_exists

            vote_feats = (
                torch.cat(
                    [
                        v_abs.float(),
                        torch.stack(
                            [
                                v_self,
                                other_cnt / 3.0,
                                any_other,
                                tot_frac,
                                is_tr.float(),
                                tr_other_voted,
                                tr_unvoted_exists,
                                tr_coll_avoidable,
                            ],
                            dim=1,
                        ),
                    ],
                    dim=1,
                )
                * is_opt.float().unsqueeze(-1)
            )  # [BT, 12]

            # Normalized weights over other-voter seats [B, T, 4] (exact 0.0 if no other seat voted)
            other_w = (v_other_mask.float() / other_cnt.clamp_min(1.0).unsqueeze(1)).view(B, T, N_SEATS_MAX)

        # Differentiable gathering of each seat's P_tok -> [B, 4, d], then memory-free bmm -> [BT, d]
        seat_P = (
            P_tok.new_zeros(B * N_SEATS_MAX + 1, d)
            .index_add(0, seat_slot, torch.where(seat_ok.unsqueeze(-1), P_tok, P_tok.new_zeros(())))[: B * N_SEATS_MAX]
            .view(B, N_SEATS_MAX, d)
        )
        other_voter_emb = torch.bmm(other_w.to(dtype), seat_P).view(BT, d)
        return self.opt_vote_proj(vote_feats.to(dtype)).to(dtype) + self.voter_seat_to_opt(other_voter_emb).to(dtype)


def attach_team_features(net: nn.Module, layout: TokenLayout) -> TeamFeaturesModule:
    """Attach zero-initialized `net.team_features` and bind Dense/Packed extension hooks on `net`.

    All new trainable parameters live strictly under `net.team_features` (`team_features.*` keys).
    Existing `net` state_dict keys and module hierarchy remain untouched.
    """
    if hasattr(net, "team_features"):
        raise RuntimeError("team_features is already attached to this network")

    dev = next(net.parameters()).device
    dim = int(net.cfg.dim)
    aux_slot = layout.slot(Ent.ACTION, ActionCol.AUX)
    aux_id_pos = _find_action_aux_id_pos(net, aux_slot)

    tf = TeamFeaturesModule(layout, dim, aux_id_pos=aux_id_pos).to(dev)
    net.add_module("team_features", tf)

    # Hook 0: strip non-CRYSTAL_CLICK ActionCol.AUX id lookup (avoids MEND vs CrystalSphereToolType collision)
    def _decoder_aux_hook(_mod: nn.Module, args: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        dec_types, raw = args
        ids, wide = output
        return tf.mask_non_crystal_action_aux(dec_types, raw, ids), wide

    net.decoder.register_forward_hook(_decoder_aux_hook)

    # Hook 1: replace CleanGeneralMech.forward with seat-permutation-symmetric variant (no state_dict key changes)
    # Single-forward handoff avoids recomputing `_compute_per_seat_mech_state` in `extra_entity_delta`.
    seat_mech_handoff: list[tuple[Any, ...]] = []
    cm: CleanGeneralMech | None = getattr(net, "clean_mech", None)
    if cm is not None:
        def _sym_clean_mech_forward(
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
            state_box: dict[str, Any] = {}
            out = forward_symmetric_clean_mech(
                cm,
                tf._fc_dmg_slots,
                types,
                raw,
                rel,
                edges,
                dest,
                B,
                T,
                out_dtype,
                has_map_nodes=has_map_nodes,
                has_options=has_options,
                has_forecast=has_forecast,
                state_out=state_box,
            )
            seat_mech_handoff.clear()
            seat_mech_handoff.append((types, raw, rel, dest, B, T, state_box["seat_mech_bs"]))
            return out

        cm.forward = _sym_clean_mech_forward  # type: ignore[method-assign]

    # Hook 2: extra_entity_delta (called by both SpireToE2EStudent.encode_trunk_input & packed_student)
    def _extra_entity_delta(
        batch: dict[str, Any],
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        x: Tensor,
    ) -> Tensor:
        cached_seat_mech: Tensor | None = None
        if seat_mech_handoff:
            c_types, c_raw, c_rel, c_dest, c_b, c_t, c_sm = seat_mech_handoff.pop()
            b_cur, t_cur = int(batch["tok_mask"].shape[0]), int(batch["tok_mask"].shape[1])
            if (
                c_types is types
                and c_raw is raw
                and c_rel is rel
                and c_dest is dest
                and c_b == b_cur
                and c_t == t_cur
            ):
                cached_seat_mech = c_sm
        return tf.extra_entity_delta(cm, batch, types, raw, rel, dest, x, seat_mech_bs=cached_seat_mech)

    net.extra_entity_delta = _extra_entity_delta  # type: ignore[method-assign]

    # Hook 3: extra_token_delta (called by both SpireToE2EStudent.encode_trunk_input & packed_student)
    def _extra_token_delta(
        batch: dict[str, Any],
        P_tok: Tensor,
        tok_types: Tensor,
        tok_raw: Tensor,
        g_idx: Tensor,
        B: int,
        T: int,
        *,
        has_options: bool = True,
    ) -> Tensor | None:
        return tf.extra_token_delta(batch, P_tok, tok_types, tok_raw, g_idx, B, T, has_options=has_options)

    net.extra_token_delta = _extra_token_delta  # type: ignore[method-assign]

    return tf


__all__ = [
    "MEND_TGT_DIM",
    "N_SEATS_MAX",
    "OPT_VOTE_DIM",
    "SEAT_MECH_DIM",
    "SEAT_SCREEN_REL_DIM",
    "SEAT_SCREEN_VOCAB",
    "TEAM_FEATURES_PREFIX",
    "TeamFeaturesModule",
    "attach_team_features",
    "forward_symmetric_clean_mech",
]
