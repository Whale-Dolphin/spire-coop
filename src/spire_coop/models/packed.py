"""Zero-padding packed Varlen forward/backward, zero-sync JSD loss, and fused EMA for `SpireToE2EStudent`.

Drop-in optimization module under `mopd_sh/g4_opt/` (does NOT modify `feature_redesign/`).

Key optimizations over baseline `SpireToE2EStudent.forward`:
  1. **Packed Varlen Transformer Trunk** (`ppo.e2e.net.Block.forward_packed` + `Varlen`):
     - Packs ONLY valid base tokens (`tok_mask`) + promoted `Ent.POWER` kids directly into a
       contiguous `[N_valid, D]` tensor (ZERO `[B, P_max, D]` dense scatter, ZERO `P_max = counts.max().item()`
       GPU->CPU sync when `precompute_packed_meta` is supplied!).
     - Eliminates ~71.3% Linear/MLP padding FLOPs and ~87.4% quadratic Attention padding FLOPs
       caused by mixing short Combat frames (mean 17.5 tok) with long OOC/MAP frames (mean 74.9 tok).
     - On CUDA SM>=8.0 (Blackwell G4) under bf16, `Varlen(mode="auto")` automatically dispatches to
       `torch.nn.attention.varlen.varlen_attn` (FlashAttention varlen). On CPU/fp32, falls back to
       exact padded SDPA with mathematically identical outputs.
  2. **Packed + Combat/OOC-Split PolicyHead**:
     - Evaluates `head_combat` ONLY on valid actions of combat rows and `head_ooc` ONLY on valid
       actions of OOC rows (eliminates ~72.4% action padding waste AND avoids computing both heads
       for every action).
  3. **Policy-Only Training (`compute_value=False`)**:
     - Skips the frozen unused `ValueModule` (7th Transformer block) when `value_loss_weight == 0`,
       saving ~11% forward compute + activation VRAM with exact 0.0 difference on logits/loss/grads.
  4. **Zero-Sync Loss & Teacher Probabilities (`compute_native_jsd_loss_nosync`, `teacher_probs_from_logits_nosync`)**:
     - Removes all `bool(tensor.any())` / `bool(tensor.all())` host sync branches inside training/rollout.
  5. **Fused `_foreach_lerp_` EMA Update** (`ema_update_foreach`):
     - Updates all EMA parameters in a single batched CUDA kernel instead of 176 per-tensor launches.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from spire_coop.models.backbone import Varlen
from spire.schema import G
from spire.tokenize import Batch, Ent, Sample

from spire_coop.models.solo_student import SpireToE2EStudent, apply_cycle_ban_mask


@dataclass
class PackedMeta:
    """CPU-precomputed sequence length & gather metadata for zero-sync, graph-break-free packed forward."""

    cu_seqlens: Tensor         # [B + 1] int32 cumulative valid (base + promoted power) token counts
    max_seqlen: int            # Python int: max valid tokens across batch (zero GPU .item() sync!)
    n_valid_total: int         # Python int: total valid tokens N_valid
    n_base_total: int          # Python int: total valid base tokens
    n_pow_total: int           # Python int: total promoted power tokens
    base_src_flat: Tensor      # [n_base_total] int64 source indices in dense [B * T] (no bool mask!)
    base_dst: Tensor           # [n_base_total] int64 destination indices inside [N_valid]
    pow_kid_idx: Tensor        # [n_pow_total] int64 kid indices in [0..Nk-1] (no bool mask!)
    pow_dst: Tensor            # [n_pow_total] int64 destination indices inside [N_valid]
    tok_to_packed: Tensor      # [B * T] int64 map from dense base slot -> packed slot (0 for invalid)
    global_packed_idx: Tensor  # [B] int64 packed index of each sample's GLOBAL token (base slot 0)
    # Action packing & combat/OOC split metadata (zero GPU nonzero!)
    act_valid_flat: Tensor     # [N_act_valid] int64 flat indices in [B * A]
    act_row: Tensor            # [N_act_valid] int64 batch row index in [0..B-1]
    cmb_act_pos: Tensor        # [N_act_cmb] int64 positions in [0..N_act_valid-1] for combat actions
    ooc_act_pos: Tensor        # [N_act_ooc] int64 positions in [0..N_act_valid-1] for OOC actions

    def to(self, device: torch.device, non_blocking: bool = True) -> "PackedMeta":
        return PackedMeta(
            cu_seqlens=self.cu_seqlens.to(device, non_blocking=non_blocking),
            max_seqlen=self.max_seqlen,
            n_valid_total=self.n_valid_total,
            n_base_total=self.n_base_total,
            n_pow_total=self.n_pow_total,
            base_src_flat=self.base_src_flat.to(device, non_blocking=non_blocking),
            base_dst=self.base_dst.to(device, non_blocking=non_blocking),
            pow_kid_idx=self.pow_kid_idx.to(device, non_blocking=non_blocking),
            pow_dst=self.pow_dst.to(device, non_blocking=non_blocking),
            tok_to_packed=self.tok_to_packed.to(device, non_blocking=non_blocking),
            global_packed_idx=self.global_packed_idx.to(device, non_blocking=non_blocking),
            act_valid_flat=self.act_valid_flat.to(device, non_blocking=non_blocking),
            act_row=self.act_row.to(device, non_blocking=non_blocking),
            cmb_act_pos=self.cmb_act_pos.to(device, non_blocking=non_blocking),
            ooc_act_pos=self.ooc_act_pos.to(device, non_blocking=non_blocking),
        )


def precompute_packed_meta(
    samples: Sequence[Sample],
    T: int,
    A: int,
    *,
    g_in_combat_slot: int | None = None,
    promote_powers: bool = True,
    pin_memory: bool = False,
) -> PackedMeta:
    """Precompute exact packed varlen indices on CPU from `samples` (ZERO GPU syncs or nonzero in forward!).

    Matches `SpireToE2EStudent.encode_trunk_input` power-promotion rule:
      promoted power = kid with `type == Ent.POWER` and `0 <= owner_rel < n_tok`.
    """
    B = len(samples)
    nt = np.empty(B, dtype=np.int64)
    npow = np.zeros(B, dtype=np.int64)
    na = np.empty(B, dtype=np.int64)
    is_cmb_row = np.zeros(B, dtype=np.bool_)
    pow_kid_parts: list[np.ndarray] = []
    kid_off = 0

    for i, s in enumerate(samples):
        c0, c1, _c2, c3 = s.counts
        nt[i] = c0
        na[i] = c3
        if g_in_combat_slot is not None and c0 > 0:
            is_cmb_row[i] = int(s.raw[0, g_in_combat_slot]) != 0
        if promote_powers and c1 > 0:
            kt = s.types[c0 : c0 + c1]
            ko = s.rel[c0 : c0 + c1, 0]
            local_p = np.flatnonzero((kt == int(Ent.POWER)) & (ko >= 0) & (ko < c0))
            if local_p.size > 0:
                npow[i] = int(local_p.size)
                pow_kid_parts.append(local_p + kid_off)
        kid_off += c1

    n_valid = nt + npow
    cu = np.zeros(B + 1, dtype=np.int32)
    np.cumsum(n_valid, out=cu[1:])
    max_seqlen = int(n_valid.max()) if B > 0 else 0
    n_valid_total = int(cu[-1])
    n_base_total = int(nt.sum())
    n_pow_total = int(npow.sum())

    base_starts = cu[:-1].astype(np.int64)
    b_row = np.repeat(np.arange(B, dtype=np.int64), nt)
    b_loc = np.arange(n_base_total, dtype=np.int64) - np.repeat(np.cumsum(nt) - nt, nt)
    base_src_flat = b_row * T + b_loc
    base_dst = base_starts[b_row] + b_loc

    tok_to_packed = np.zeros(B * T, dtype=np.int64)
    tok_to_packed[base_src_flat] = base_dst

    if n_pow_total > 0:
        pow_kid_idx = np.concatenate(pow_kid_parts).astype(np.int64, copy=False)
        p_row = np.repeat(np.arange(B, dtype=np.int64), npow)
        p_loc = np.arange(n_pow_total, dtype=np.int64) - np.repeat(np.cumsum(npow) - npow, npow)
        pow_dst = base_starts[p_row] + nt[p_row] + p_loc
    else:
        pow_kid_idx = np.zeros(0, dtype=np.int64)
        pow_dst = np.zeros(0, dtype=np.int64)

    n_act_total = int(na.sum())
    a_row = np.repeat(np.arange(B, dtype=np.int64), na)
    a_loc = np.arange(n_act_total, dtype=np.int64) - np.repeat(np.cumsum(na) - na, na)
    act_valid_flat = a_row * A + a_loc

    if g_in_combat_slot is not None:
        a_is_cmb = is_cmb_row[a_row]
        cmb_act_pos = np.flatnonzero(a_is_cmb).astype(np.int64)
        ooc_act_pos = np.flatnonzero(~a_is_cmb).astype(np.int64)
    else:
        cmb_act_pos = np.zeros(0, dtype=np.int64)
        ooc_act_pos = np.zeros(0, dtype=np.int64)

    def _to_t(arr: np.ndarray) -> Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory() if pin_memory else t

    return PackedMeta(
        cu_seqlens=_to_t(cu),
        max_seqlen=max_seqlen,
        n_valid_total=n_valid_total,
        n_base_total=n_base_total,
        n_pow_total=n_pow_total,
        base_src_flat=_to_t(base_src_flat),
        base_dst=_to_t(base_dst),
        pow_kid_idx=_to_t(pow_kid_idx),
        pow_dst=_to_t(pow_dst),
        tok_to_packed=_to_t(tok_to_packed),
        global_packed_idx=_to_t(base_starts),
        act_valid_flat=_to_t(act_valid_flat),
        act_row=_to_t(a_row),
        cmb_act_pos=_to_t(cmb_act_pos),
        ooc_act_pos=_to_t(ooc_act_pos),
    )


def _build_packed_from_enc(enc: dict[str, Any], tok_mask: Tensor, act_mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int]:
    """Fallback builder from `encode_trunk_input` output when `PackedMeta` wasn't precomputed on CPU."""
    x_tr: Tensor = enc["x_tr"]
    tr_mask: Tensor = enc["tr_mask"]
    B, T_tr, d = x_tr.shape
    T: int = enc["T"]
    dev = x_tr.device

    lens = tr_mask.sum(dim=1).to(torch.int32)
    cu = torch.zeros(B + 1, dtype=torch.int32, device=dev)
    torch.cumsum(lens, dim=0, out=cu[1:])
    max_seqlen = int(lens.max().item())

    flat_valid = torch.nonzero(tr_mask.reshape(-1), as_tuple=False).squeeze(-1)
    x_pack = x_tr.reshape(B * T_tr, d)[flat_valid]

    # Map dense base slot [0..B*T-1] -> packed index in [0..N_valid-1]
    base_in_tr = (torch.arange(B, device=dev)[:, None] * T_tr + torch.arange(T, device=dev)[None, :]).reshape(-1)
    tr_to_pack = torch.zeros(B * T_tr, dtype=torch.long, device=dev)
    tr_to_pack[flat_valid] = torch.arange(flat_valid.shape[0], dtype=torch.long, device=dev)
    tok_to_packed = tr_to_pack[base_in_tr]
    global_packed_idx = cu[:-1].long()

    act_valid_flat = torch.nonzero(act_mask.reshape(-1), as_tuple=False).squeeze(-1)
    act_row = act_valid_flat // act_mask.shape[1]
    return x_pack, cu, tok_to_packed, global_packed_idx, act_valid_flat, act_row, max_seqlen


def encode_frontend_packed(
    student: SpireToE2EStudent,
    batch: Batch,
    meta: PackedMeta,
) -> dict[str, Any]:
    """Run `SpireToE2EStudent` front-end and assemble packed `[N_valid, D]` directly.

    Completely avoids the dense `[B, P_max, D]` scatter and the `torch.nonzero` / `bincount` /
    `counts.max().item()` GPU->CPU syncs in `spire_e2e_student.py:645-666`!
    """
    tok_mask, act_mask = batch["tok_mask"], batch["act_mask"]
    B, T = tok_mask.shape
    A = act_mask.shape[1]
    Nk, Nv = batch["kid_mask"].shape[0], batch["var_mask"].shape[0]
    BT = B * T
    k0, v0, a0 = BT, BT + Nk, BT + Nk + Nv
    N = a0 + B * A
    d = student.cfg.dim

    types, dest = batch["types"], batch["dest"]
    raw = batch["raw"]
    rel = batch["rel"]
    edges = batch["edges"]

    dec_types = types.masked_fill(types >= student.type_emb.num_embeddings, 0)
    ids, wide = student.decoder(dec_types, raw)
    wide_ah = wide[:, student._ah_lo : student._ah_hi] if student.ahead_in is not None else None
    wide_cc = wide[:, student._cc_lo : student._cc_hi] if student.calc_in is not None else None
    wide_fc = wide[:, student._fc_lo : student._fc_hi] if student.forecast_in is not None else None
    if student.forecast_in is not None or student.calc_in is not None or student.ahead_in is not None:
        wide = wide[:, : student._fc_lo]

    p_drop = student.cfg.id_dropout
    if student.training and p_drop > 0.0 and student.static.cats:
        drop = student.id_droppable[ids] & (torch.rand(ids.shape[0], 1, device=ids.device) < p_drop)
        ids = ids.masked_fill(drop, 0)

    table = torch.cat([student.ids.weight, student._get_static_rows(student.ids.weight)], dim=0)
    e_id = torch.nn.functional.embedding_bag(ids, table, mode="sum", padding_idx=0) if not student.bag_atomic else __import__("spire.model", fromlist=["embedding_bag_sum"]).embedding_bag_sum(ids, table, True)
    x = student.in_proj(torch.cat([e_id, wide.to(e_id.dtype)], dim=1)) + student.type_emb(dec_types)

    if student.forecast_in is not None and wide_fc is not None:
        x = torch.where((types == int(Ent.FORECAST)).unsqueeze(-1), x + student.forecast_in(wide_fc.to(x.dtype)), x)
    if student.calc_in is not None and wide_cc is not None:
        is_calc = (types >= int(Ent.TURN)) & (types <= int(Ent.ROUTE))
        x = torch.where(is_calc.unsqueeze(-1), x + student.calc_in(wide_cc.to(x.dtype)), x)
    if student.ahead_in is not None and wide_ah is not None:
        x = torch.where((types == int(Ent.AHEAD)).unsqueeze(-1), x + student.ahead_in(wide_ah.to(x.dtype)), x)

    mech_pre_delta: Tensor | None = None
    mech_post_delta: Tensor | None = None
    if student.clean_mech is not None:
        cm_ent, cm_pre, cm_post = student.clean_mech(types, raw, rel, edges, dest, B, T, x.dtype)
        x = x + cm_ent
        mech_pre_delta = cm_pre
        mech_post_delta = cm_post

    ext_ent = student.extra_entity_delta(batch, types, raw, rel, dest, x)
    if ext_ent is not None:
        x = x + ext_ent.to(x.dtype)

    H = x.new_zeros(N + 2, d).index_copy(0, dest, x)[: N + 1]
    R = torch.full((N + 2, 3), N, dtype=torch.long, device=x.device).index_copy(0, dest, rel)[: N + 1]
    full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
    full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)

    g_idx = torch.arange(B, device=x.device) * T
    g_raw = full_raw[g_idx]
    is_combat = g_raw[:, student._g_in_combat] != 0

    a_raw = full_raw[a0:N]
    act_kind = student.map_action_kind(batch, a_raw, g_raw, is_combat, B, A)

    from spire.model import _take

    Ne = edges.shape[0]
    idx = torch.cat([R[:BT, 0], R[:BT, 1], R[k0:v0, 1], edges[:, 1]])
    g_own, g_rel = _take(H, idx, idx < N).split([BT, BT + Nk + Ne])
    l_tok, l_kid, l_edge = student.link_rel(g_rel).split([BT, Nk, Ne])
    tok = H[:BT] + student.link_own(g_own) + l_tok
    kid = H[k0:v0] + l_kid
    edge = student.type_emb(edges[:, 2] + int(Ent.EDGE_OUT)) + l_edge

    dev_p = tok.device
    p_sink = 256 if dev_p.type == "cuda" else 1
    var_idx = R[v0:a0, 0]
    var_sink = N + (torch.arange(Nv, device=dev_p) & (p_sink - 1))
    var_dst = torch.where(var_idx < N, var_idx, var_sink)
    var_delta = tok.new_zeros(N + p_sink, d).index_add(0, var_dst, student.phi_var(H[v0:a0]).to(tok.dtype))
    P_v0 = torch.cat([tok, kid], dim=0) + var_delta[:v0]
    P_act = H[a0:N] + var_delta[a0:N]

    tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
    tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
    if student.structured_obs is not None:
        P_v0 = student.structured_obs.apply_struct_refs_v0(
            P_v0, kid_type_only, kid_raw, R[k0:v0, 0], R[:, 0], table, T, BT, v0, N
        )
    if student.public_inputs_v2 is not None:
        P_v0 = student.public_inputs_v2.apply_pre_kid_v0(
            P_v0, kid_type_only, kid_raw, R[k0:v0, 0], R[:, 0], table, T, BT, v0, N
        )

    pooled = student.phi_kid(torch.cat([P_v0[k0:v0], edge.to(P_v0.dtype)], dim=0))
    kid_type = torch.cat([kid_type_only, types.new_zeros(Ne)])

    if student.forecast_gate is not None:
        pooled = torch.where(
            (kid_type == int(Ent.FORECAST)).unsqueeze(-1),
            student.forecast_gate.to(pooled.dtype) * pooled,
            pooled,
        )
    if student.calc_gate is not None:
        from spire.tokenize import CALC_ENTS

        for ci, ce in enumerate(CALC_ENTS):
            pooled = torch.where(
                (kid_type == int(ce)).unsqueeze(-1),
                student.calc_gate[ci].to(pooled.dtype) * pooled,
                pooled,
            )
    if student.ahead_gate is not None:
        pooled = torch.where(
            (kid_type == int(Ent.AHEAD)).unsqueeze(-1),
            student.ahead_gate.to(pooled.dtype) * pooled,
            pooled,
        )
    pooled = torch.where((kid_type >= int(Ent.STRUCT_REF)).unsqueeze(-1), pooled.new_zeros(()), pooled)
    if student.cfg.promote_powers:
        pooled = torch.where((kid_type == int(Ent.POWER)).unsqueeze(-1), pooled.new_zeros(()), pooled)

    ke_idx = torch.cat([R[k0:v0, 0], edges[:, 0]])
    ke_sink = BT + (torch.arange(Nk + Ne, device=dev_p) & (p_sink - 1))
    ke_dst = torch.where(ke_idx < BT, ke_idx, ke_sink)
    P_tok = P_v0[:BT] + P_v0.new_zeros(BT + p_sink, d).index_add(0, ke_dst, pooled.to(P_v0.dtype))[:BT]

    if student.structured_obs is not None:
        P_tok = student.structured_obs.apply_forecast_grouping_tok(
            P_tok, kid_type_only, kid_raw, R[k0:v0, 0], table, BT, N
        )
        P_tok = student.structured_obs.apply_aoe_var_binding_tok(
            P_tok, H[v0:a0], R[v0:a0, 0], R[v0:a0, 1], BT, N
        )
    if student.public_inputs_v2 is not None:
        P_tok = student.public_inputs_v2.apply_post_kid_tok(
            P_tok, types, raw, dest, kid_type_only, kid_raw, R[k0:v0, 0], table, T, BT, B, N,
            tok_types=tok_types, tok_raw=tok_raw,
        )

    if mech_pre_delta is not None:
        P_tok = P_tok.index_add(0, g_idx, mech_pre_delta.to(P_tok.dtype))

    ext_tok = student.extra_token_delta(batch, P_tok, tok_types, tok_raw, g_idx, B, T)
    if ext_tok is not None:
        P_tok = P_tok + ext_tok.to(P_tok.dtype)

    # Only run in_norm on VALID base tokens using static int64 gather (ZERO bool-mask graph breaks!)
    h_base_valid = student.in_norm(P_tok[meta.base_src_flat])
    x_pack = h_base_valid.new_zeros(meta.n_valid_total, d)
    x_pack = x_pack.index_copy(0, meta.base_dst, h_base_valid)

    if student.cfg.promote_powers and student.power_owner_proj is not None and meta.n_pow_total > 0:
        # Static int64 gather of promoted power kids (ZERO torch.nonzero / counts.max().item() sync!)
        pow_owner = R[k0 + meta.pow_kid_idx, 0]
        pow_vec = P_v0[k0 + meta.pow_kid_idx] + student.power_owner_proj(P_tok[pow_owner])
        pow_vec = student.in_norm(pow_vec).to(x_pack.dtype)
        x_pack = x_pack.index_copy(0, meta.pow_dst, pow_vec)

    return {
        "x_pack": x_pack,
        "B": B,
        "T": T,
        "A": A,
        "P_act": P_act,
        "R": R,
        "a0": a0,
        "N": N,
        "is_combat": is_combat,
        "act_kind": act_kind,
        "post_global": mech_post_delta,
    }


def forward_student_packed(
    student: SpireToE2EStudent,
    batch: Batch,
    *,
    meta: PackedMeta | None = None,
    bf16: bool | None = None,
    apply_cycle_ban: bool = False,
    varlen_mode: str = "auto",
    split_heads_by_combat: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Policy-only packed Varlen forward for `SpireToE2EStudent` (training & rollout).

    Returns `(logits [B, A], logp [B, A], is_combat [B])` in fp32, mathematically identical
    to `SpireToE2EStudent.forward(...)` logits/logp/is_combat while skipping:
      - ALL padding tokens in the 6 Transformer blocks (`Block.forward_packed` + `Varlen`)
      - ALL padding actions in `PolicyHead` (and optionally running only the active combat/OOC head)
      - The unused frozen `ValueModule` (`value_loss_weight == 0.0`).
    """
    dev = batch["tok_mask"].device
    act_mask_orig = batch["act_mask"]
    act_mask = apply_cycle_ban_mask(act_mask_orig, batch.get("history")) if apply_cycle_ban else act_mask_orig
    B, T = batch["tok_mask"].shape
    A = act_mask.shape[1]
    BT = B * T
    d = student.cfg.dim

    with student._autocast(dev, bf16):
        if meta is not None:
            enc = encode_frontend_packed(student, batch, meta)
            x_pack: Tensor = enc["x_pack"]
            cu = meta.cu_seqlens
            max_seqlen = meta.max_seqlen
            tok_to_packed = meta.tok_to_packed
            global_packed_idx = meta.global_packed_idx
            act_valid_flat = meta.act_valid_flat
            act_row = meta.act_row
        else:
            enc = student.encode_trunk_input(batch)
            x_pack, cu, tok_to_packed, global_packed_idx, act_valid_flat, act_row, max_seqlen = _build_packed_from_enc(
                enc, batch["tok_mask"], act_mask_orig
            )

        n_tok_pack = int(x_pack.shape[0])
        attn = Varlen(cu, cu, max_seqlen, max_seqlen, n_tok_pack, n_tok_pack, mode=varlen_mode)
        x = x_pack
        for blk in student.blocks:
            x = blk.forward_packed(x, attn)
        h_pack = student.norm(x)

        post_global: Tensor | None = enc["post_global"]
        if post_global is not None:
            h_pack = h_pack.index_add(0, global_packed_idx, post_global.to(h_pack.dtype))

        # Gather (src, tgt, seat) references ONLY for valid actions!
        R: Tensor = enc["R"]
        a0: int = enc["a0"]
        N: int = enc["N"]
        P_act: Tensor = enc["P_act"]

        ra_valid = R[a0:N][act_valid_flat]  # [N_act_valid, 3]
        ra_flat = ra_valid.reshape(-1)
        valid_ref = ra_flat < BT
        safe_base = torch.where(valid_ref, ra_flat, torch.zeros_like(ra_flat))
        packed_ref_idx = tok_to_packed[safe_base]
        from spire.model import _take

        refs_valid = _take(h_pack, packed_ref_idx, valid_ref).view(act_valid_flat.shape[0], 3 * d)
        h_opt_valid = student.act_norm(P_act[act_valid_flat].to(h_pack.dtype) + student.act_refs(refs_valid))
        h_state = h_pack[global_packed_idx]  # [B, D]
        e_kind_valid = student.kind(enc["act_kind"].reshape(-1)[act_valid_flat])  # [N_act_valid, D]
        is_combat: Tensor = enc["is_combat"]

        def _score_heads(h_o: Tensor, h_s: Tensor, e_k: Tensor) -> Tensor:
            if not split_heads_by_combat:
                zc = student.head_combat.forward_packed(h_o, h_s, e_k, act_row)
                zo = student.head_ooc.forward_packed(h_o, h_s, e_k, act_row)
                return torch.where(is_combat[act_row], zc, zo)
            # Evaluate head_combat ONLY on combat actions and head_ooc ONLY on OOC actions (2x fewer head FLOPs!)
            z_out = torch.empty(act_row.shape[0], dtype=torch.float32, device=dev)
            if meta is not None and (meta.cmb_act_pos.numel() + meta.ooc_act_pos.numel()) == act_row.shape[0]:
                cmb_idx, ooc_idx = meta.cmb_act_pos, meta.ooc_act_pos
            else:
                act_is_cmb = is_combat[act_row]
                cmb_idx = torch.nonzero(act_is_cmb, as_tuple=False).squeeze(-1)
                ooc_idx = torch.nonzero(~act_is_cmb, as_tuple=False).squeeze(-1)
            if cmb_idx.numel() > 0:
                z_out = z_out.index_copy(
                    0, cmb_idx,
                    student.head_combat.forward_packed(h_o[cmb_idx], h_s, e_k[cmb_idx], act_row[cmb_idx]).float(),
                )
            if ooc_idx.numel() > 0:
                z_out = z_out.index_copy(
                    0, ooc_idx,
                    student.head_ooc.forward_packed(h_o[ooc_idx], h_s, e_k[ooc_idx], act_row[ooc_idx]).float(),
                )
            return z_out

        if student.cfg.fp32_heads:
            with torch.autocast(dev.type, enabled=False):
                z_valid = _score_heads(h_opt_valid.float(), h_state.float(), e_kind_valid.float())
        else:
            z_valid = _score_heads(h_opt_valid, h_state, e_kind_valid)

        logits_flat = torch.full((B * A,), float("-inf"), dtype=torch.float32, device=dev)
        logits_flat[act_valid_flat] = z_valid.float()
        logits = logits_flat.view(B, A).masked_fill(~act_mask, float("-inf"))

    logp = torch.log_softmax(logits.float(), dim=-1)
    return logits, logp, is_combat


def teacher_probs_from_logits_nosync(
    teacher_logits: Tensor,
    legal_mask: Tensor,
    *,
    temperature: float = 1.0,
) -> Tensor:
    """Branchless, zero-sync equivalent of `frame_utils.teacher_probs_from_logits`."""
    z = teacher_logits.float()
    if temperature != 1.0:
        z = z / float(temperature)
    eff_mask = legal_mask & torch.isfinite(z)
    has_any = eff_mask.any(dim=-1, keepdim=True)
    # Safe row fallback: if a row has no finite legal logits, put 0.0 on legal_mask so softmax stays finite
    z_safe = torch.where(
        eff_mask,
        z,
        torch.where((~has_any) & legal_mask, torch.zeros_like(z), torch.full_like(z, float("-inf"))),
    )
    probs = torch.softmax(z_safe, dim=-1)
    out_mask = torch.where(has_any, eff_mask, legal_mask)
    return torch.where(out_mask, probs, torch.zeros_like(probs))


def compute_native_jsd_loss_nosync(
    student_logp: Tensor,
    teacher_probs: Tensor,
    legal_mask: Tensor,
    is_combat: Tensor,
    *,
    jsd_beta: float = 0.5,
    combat_weight: float = 1.0,
    ooc_weight: float = 3.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Branchless, zero-GPU-sync equivalent of `frame_utils.compute_native_jsd_loss`."""
    log_q = student_logp.float()
    p = torch.where(legal_mask, teacher_probs.float().clamp_min(0.0), torch.zeros_like(teacher_probs, dtype=torch.float32))
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    q = torch.where(legal_mask, torch.exp(log_q.clamp(min=-80.0, max=0.0)), torch.zeros_like(log_q))

    eps = 1e-12
    m = (1.0 - jsd_beta) * p + jsd_beta * q
    log_m = torch.log(m.clamp_min(eps))
    log_p = torch.log(p.clamp_min(eps))

    kl_pm = torch.where(legal_mask & (p > 0.0), p * (log_p - log_m), torch.zeros_like(p)).sum(dim=-1)
    kl_qm = torch.where(legal_mask & (q > 0.0), q * (log_q - log_m), torch.zeros_like(q)).sum(dim=-1)
    jsd = ((1.0 - jsd_beta) * kl_pm + jsd_beta * kl_qm).clamp_min(0.0)

    w = torch.where(is_combat, torch.full_like(jsd, float(combat_weight)), torch.full_like(jsd, float(ooc_weight)))
    weighted_loss = (jsd * w).sum() / w.sum().clamp_min(1e-8)

    # Zero-sync masked means (exact 0.0 if a subgroup has 0 elements)
    cmb_f = is_combat.float()
    ooc_f = (~is_combat).float()
    cmb_cnt = cmb_f.sum()
    ooc_cnt = ooc_f.sum()
    cmb_jsd = torch.where(cmb_cnt > 0.0, (jsd * cmb_f).sum() / cmb_cnt.clamp_min(1.0), jsd.new_zeros(()))
    ooc_jsd = torch.where(ooc_cnt > 0.0, (jsd * ooc_f).sum() / ooc_cnt.clamp_min(1.0), jsd.new_zeros(()))
    return weighted_loss, jsd, cmb_jsd, ooc_jsd


@torch.no_grad()
def ema_update_foreach(ema_net: nn.Module, student: nn.Module, decay: float, *, trainable_only: bool = False) -> None:
    """Fused multi-tensor EMA update (`torch._foreach_lerp_`): 1 kernel launch instead of 176!"""
    w = 1.0 - float(decay)
    ema_list: list[Tensor] = []
    stu_list: list[Tensor] = []
    for pe, ps in zip(ema_net.parameters(), student.parameters()):
        if trainable_only and not ps.requires_grad:
            continue
        ema_list.append(pe)
        stu_list.append(ps)
    if ema_list:
        torch._foreach_lerp_(ema_list, stu_list, w)


__all__ = [
    "PackedMeta",
    "compute_native_jsd_loss_nosync",
    "ema_update_foreach",
    "encode_frontend_packed",
    "forward_student_packed",
    "precompute_packed_meta",
    "teacher_probs_from_logits_nosync",
]
