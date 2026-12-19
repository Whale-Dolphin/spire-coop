"""Packed Varlen Transformer forward/policy for `MultiSeatSpireStudent` & `CentralizedTeamCritic`.

Reuses `mopd_sh/g4_opt/packed_student.py` (`Varlen`, `PackedMeta`, `encode_frontend_packed`,
`forward_student_packed`, `ema_update_foreach`, `teacher_probs_from_logits_nosync`,
`compute_native_jsd_loss_nosync`) without modifying `feature_redesign/` or `g4_opt/`.

Phase 2 additions (opt-in via `meta` / `sync_free=True`, default OFF):
  - `MpPackedMeta` & `precompute_mp_packed_meta`: CPU-precomputed packed indices for
    base + promoted power + comm tokens + valid actions + combat/OOC split -> ZERO GPU-CPU
    syncs (`lens.max().item()`, `torch.nonzero`, `counts.max().item()`) and 0 dynamo breaks!
  - `CriticPackedMeta` & `precompute_critic_packed_meta`: CPU-precomputed packed indices for
    BOTH `CentralizedTeamCritic` trunk AND packed `ValueModule` (`Block.forward_query` + `Varlen`
    FlashAttention varlen instead of unpacking to dense `[B, T_tr, D]` + boolean-mask SDPA!).
  - Optional `bucket_pad_mult`: rounds `max_seqlen` up to a multiple of `M` so `torch.compile(dynamic=True)`
    avoids per-length guard recompilations while staying mathematically bit-exact.
  - Optional `return_hidden_after_layer` & `shared_trunk_pack`: detached bottom-(L-K) trunk
    reuse for experimental `--critic-share-actor-trunk` with strict gradient isolation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from spire.model import _take
from spire.tokenize import Batch, Ent, Sample

from spire_coop.models.backbone import Varlen
from spire_coop.models.packed import (
    PackedMeta,
    compute_native_jsd_loss_nosync,
    ema_update_foreach,
    encode_frontend_packed,
    forward_student_packed,
    precompute_packed_meta,
    teacher_probs_from_logits_nosync,
)
from spire_coop.models.mp_student import (
    CentralizedTeamCritic,
    CriticOut,
    MultiSeatExtras,
    MultiSeatSpireStudent,
    TeamCriticExtras,
)


def _round_up_bucket(val: int, mult: int) -> int:
    if mult <= 1 or val <= 0:
        return int(val)
    return int(((val + mult - 1) // mult) * mult)


@dataclass
class MpPackedMeta:
    """CPU-precomputed packed metadata for zero-sync, graph-break-free `forward_mp_student_packed`."""

    cu_seqlens: Tensor         # [B + 1] int32
    max_seqlen: int            # Python int (optionally bucket-rounded for torch.compile)
    n_valid_total: int         # Python int N_valid
    n_base_total: int          # Python int
    n_pow_total: int           # Python int
    n_comm_total: int          # Python int
    tok_b_packed: Tensor       # [N_valid] int64 batch index for each packed token
    base_src_flat: Tensor      # [n_base_total] int64 in [0..B*T-1]
    base_dst: Tensor           # [n_base_total] int64 in [0..N_valid-1]
    pow_kid_idx: Tensor        # [n_pow_total] int64 in [0..Nk-1]
    pow_dst: Tensor            # [n_pow_total] int64 in [0..N_valid-1]
    comm_src_flat: Tensor      # [n_comm_total] int64 in [0..B*M_opt-1]
    comm_dst: Tensor           # [n_comm_total] int64 in [0..N_valid-1]
    tok_to_packed: Tensor      # [B * T] int64
    global_packed_idx: Tensor  # [B] int64
    act_valid_flat: Tensor     # [N_act_valid] int64 in [0..B*A-1]
    act_row: Tensor            # [N_act_valid] int64 in [0..B-1]
    cmb_act_pos: Tensor        # [N_act_cmb] int64 in [0..N_act_valid-1]
    ooc_act_pos: Tensor        # [N_act_ooc] int64 in [0..N_act_valid-1]
    n_act_valid: int           # Python int
    n_act_cmb: int             # Python int
    n_act_ooc: int             # Python int

    def to(self, device: torch.device | str, non_blocking: bool = True) -> "MpPackedMeta":
        dev = torch.device(device)
        nb = bool(non_blocking) and dev.type == "cuda"
        return MpPackedMeta(
            cu_seqlens=self.cu_seqlens.to(dev, non_blocking=nb),
            max_seqlen=self.max_seqlen,
            n_valid_total=self.n_valid_total,
            n_base_total=self.n_base_total,
            n_pow_total=self.n_pow_total,
            n_comm_total=self.n_comm_total,
            tok_b_packed=self.tok_b_packed.to(dev, non_blocking=nb),
            base_src_flat=self.base_src_flat.to(dev, non_blocking=nb),
            base_dst=self.base_dst.to(dev, non_blocking=nb),
            pow_kid_idx=self.pow_kid_idx.to(dev, non_blocking=nb),
            pow_dst=self.pow_dst.to(dev, non_blocking=nb),
            comm_src_flat=self.comm_src_flat.to(dev, non_blocking=nb),
            comm_dst=self.comm_dst.to(dev, non_blocking=nb),
            tok_to_packed=self.tok_to_packed.to(dev, non_blocking=nb),
            global_packed_idx=self.global_packed_idx.to(dev, non_blocking=nb),
            act_valid_flat=self.act_valid_flat.to(dev, non_blocking=nb),
            act_row=self.act_row.to(dev, non_blocking=nb),
            cmb_act_pos=self.cmb_act_pos.to(dev, non_blocking=nb),
            ooc_act_pos=self.ooc_act_pos.to(dev, non_blocking=nb),
            n_act_valid=self.n_act_valid,
            n_act_cmb=self.n_act_cmb,
            n_act_ooc=self.n_act_ooc,
        )


def precompute_mp_packed_meta(
    samples: Sequence[Sample],
    mp_extras_cpu: MultiSeatExtras | None,
    T: int,
    A: int,
    *,
    g_in_combat_slot: int | None = None,
    promote_powers: bool = True,
    pin_memory: bool = False,
    bucket_pad_mult: int = 0,
) -> MpPackedMeta:
    """Precompute exact packed indices for `forward_mp_student_packed` on CPU (ZERO GPU syncs!)."""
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

    # Comm tokens per sample (when present on mp_extras_cpu)
    ncomm = np.zeros(B, dtype=np.int64)
    comm_src_flat = np.zeros(0, dtype=np.int64)
    if (
        mp_extras_cpu is not None
        and mp_extras_cpu.comm_opt_mask is not None
        and mp_extras_cpu.comm_opt_mask.shape[1] > 0
    ):
        cm_np = mp_extras_cpu.comm_opt_mask.detach().cpu().numpy().astype(np.bool_, copy=False)
        ncomm = cm_np.sum(axis=1, dtype=np.int64)
        comm_src_flat = np.flatnonzero(cm_np.reshape(-1)).astype(np.int64)

    n_valid = nt + npow + ncomm
    cu = np.zeros(B + 1, dtype=np.int32)
    np.cumsum(n_valid, out=cu[1:])
    raw_max_seqlen = int(n_valid.max()) if B > 0 else 0
    max_seqlen = _round_up_bucket(raw_max_seqlen, int(bucket_pad_mult))
    n_valid_total = int(cu[-1])
    n_base_total = int(nt.sum())
    n_pow_total = int(npow.sum())
    n_comm_total = int(ncomm.sum())

    base_starts = cu[:-1].astype(np.int64)
    tok_b_packed = np.repeat(np.arange(B, dtype=np.int64), n_valid)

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

    if n_comm_total > 0:
        c_row = np.repeat(np.arange(B, dtype=np.int64), ncomm)
        c_loc = np.arange(n_comm_total, dtype=np.int64) - np.repeat(np.cumsum(ncomm) - ncomm, ncomm)
        comm_dst = base_starts[c_row] + nt[c_row] + npow[c_row] + c_loc
    else:
        comm_dst = np.zeros(0, dtype=np.int64)

    # Effective action mask (act_mask & seat_action_mask if provided)
    if mp_extras_cpu is not None and mp_extras_cpu.seat_action_mask is not None:
        sm_np = mp_extras_cpu.seat_action_mask.detach().cpu().numpy().astype(np.bool_, copy=False)
        act_m_np = np.zeros((B, A), dtype=np.bool_)
        for i in range(B):
            k_a = int(na[i])
            if k_a > 0:
                act_m_np[i, :k_a] = True
        eff_m = act_m_np & sm_np[:, :A]
        act_valid_flat = np.flatnonzero(eff_m.reshape(-1)).astype(np.int64)
        a_row = (act_valid_flat // A).astype(np.int64) if A > 0 else np.zeros(0, dtype=np.int64)
    else:
        n_act_total = int(na.sum())
        a_row = np.repeat(np.arange(B, dtype=np.int64), na)
        a_loc = np.arange(n_act_total, dtype=np.int64) - np.repeat(np.cumsum(na) - na, na)
        act_valid_flat = a_row * A + a_loc

    if g_in_combat_slot is not None and act_valid_flat.size > 0:
        a_is_cmb = is_cmb_row[a_row]
        cmb_act_pos = np.flatnonzero(a_is_cmb).astype(np.int64)
        ooc_act_pos = np.flatnonzero(~a_is_cmb).astype(np.int64)
    else:
        cmb_act_pos = np.zeros(0, dtype=np.int64)
        ooc_act_pos = np.zeros(0, dtype=np.int64)

    use_pin = bool(pin_memory) and torch.cuda.is_available()

    def _to_t(arr: np.ndarray) -> Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory() if use_pin else t

    return MpPackedMeta(
        cu_seqlens=_to_t(cu),
        max_seqlen=max_seqlen,
        n_valid_total=n_valid_total,
        n_base_total=n_base_total,
        n_pow_total=n_pow_total,
        n_comm_total=n_comm_total,
        tok_b_packed=_to_t(tok_b_packed),
        base_src_flat=_to_t(base_src_flat),
        base_dst=_to_t(base_dst),
        pow_kid_idx=_to_t(pow_kid_idx),
        pow_dst=_to_t(pow_dst),
        comm_src_flat=_to_t(comm_src_flat),
        comm_dst=_to_t(comm_dst),
        tok_to_packed=_to_t(tok_to_packed),
        global_packed_idx=_to_t(base_starts),
        act_valid_flat=_to_t(act_valid_flat),
        act_row=_to_t(a_row),
        cmb_act_pos=_to_t(cmb_act_pos),
        ooc_act_pos=_to_t(ooc_act_pos),
        n_act_valid=int(act_valid_flat.size),
        n_act_cmb=int(cmb_act_pos.size),
        n_act_ooc=int(ooc_act_pos.size),
    )


@dataclass
class CriticPackedMeta:
    """CPU-precomputed packed metadata for zero-sync `forward_team_critic_packed` + packed `ValueModule`."""

    trunk_meta: PackedMeta     # Packing for `encode_frontend_packed` (base + promoted power tokens)
    trunk_max_seqlen: int      # Optionally bucket-rounded max_seqlen for encoder.blocks
    v_cu_seqlens: Tensor       # [B + 1] int32 cumulative lengths of [trunk_tokens; priv_opt_tokens]
    v_max_seqlen: int          # Python int (optionally bucket-rounded)
    v_n_total: int             # Python int = trunk_n_valid + v_n_priv_total
    v_n_priv_total: int        # Python int
    v_h_dst: Tensor            # [trunk_n_valid] int64 destination slots in [v_n_total]
    v_p_src_flat: Tensor       # [v_n_priv_total] int64 flat indices in [B * M_priv]
    v_p_dst: Tensor            # [v_n_priv_total] int64 destination slots in [v_n_total]
    v_global_idx: Tensor       # [B] int64 GLOBAL token index inside [v_n_total]

    def to(self, device: torch.device | str, non_blocking: bool = True) -> "CriticPackedMeta":
        dev = torch.device(device)
        nb = bool(non_blocking) and dev.type == "cuda"
        return CriticPackedMeta(
            trunk_meta=self.trunk_meta.to(dev, non_blocking=nb),
            trunk_max_seqlen=self.trunk_max_seqlen,
            v_cu_seqlens=self.v_cu_seqlens.to(dev, non_blocking=nb),
            v_max_seqlen=self.v_max_seqlen,
            v_n_total=self.v_n_total,
            v_n_priv_total=self.v_n_priv_total,
            v_h_dst=self.v_h_dst.to(dev, non_blocking=nb),
            v_p_src_flat=self.v_p_src_flat.to(dev, non_blocking=nb),
            v_p_dst=self.v_p_dst.to(dev, non_blocking=nb),
            v_global_idx=self.v_global_idx.to(dev, non_blocking=nb),
        )


def precompute_critic_packed_meta(
    team_samples: Sequence[Sample],
    critic_extras_cpu: TeamCriticExtras | None,
    T: int,
    A: int,
    *,
    g_in_combat_slot: int | None = None,
    promote_powers: bool = True,
    pin_memory: bool = False,
    bucket_pad_mult: int = 0,
) -> CriticPackedMeta:
    """Precompute packed metadata for `CentralizedTeamCritic` trunk AND packed `ValueModule`."""
    use_pin = bool(pin_memory) and torch.cuda.is_available()
    t_meta = precompute_packed_meta(
        team_samples,
        T,
        A,
        g_in_combat_slot=g_in_combat_slot,
        promote_powers=promote_powers,
        pin_memory=use_pin,
    )
    B = len(team_samples)
    h_lens = np.diff(t_meta.cu_seqlens.numpy()).astype(np.int64)
    p_lens = np.zeros(B, dtype=np.int64)
    p_src_flat = np.zeros(0, dtype=np.int64)
    if (
        critic_extras_cpu is not None
        and critic_extras_cpu.priv_opt_mask is not None
        and critic_extras_cpu.priv_opt_mask.shape[1] > 0
    ):
        pm_np = critic_extras_cpu.priv_opt_mask.detach().cpu().numpy().astype(np.bool_, copy=False)
        p_lens = pm_np.sum(axis=1, dtype=np.int64)
        p_src_flat = np.flatnonzero(pm_np.reshape(-1)).astype(np.int64)

    v_lens = h_lens + p_lens
    v_cu = np.zeros(B + 1, dtype=np.int32)
    np.cumsum(v_lens, out=v_cu[1:])
    v_starts = v_cu[:-1].astype(np.int64)
    v_n_total = int(v_cu[-1])
    v_n_priv_total = int(p_lens.sum())
    v_max_seqlen = _round_up_bucket(int(v_lens.max()) if B > 0 else 0, int(bucket_pad_mult))
    trunk_max_seqlen = _round_up_bucket(int(t_meta.max_seqlen), int(bucket_pad_mult))

    h_tot = int(t_meta.n_valid_total)
    h_row = np.repeat(np.arange(B, dtype=np.int64), h_lens)
    h_loc = np.arange(h_tot, dtype=np.int64) - np.repeat(np.cumsum(h_lens) - h_lens, h_lens)
    v_h_dst = v_starts[h_row] + h_loc

    if v_n_priv_total > 0:
        p_row = np.repeat(np.arange(B, dtype=np.int64), p_lens)
        p_loc = np.arange(v_n_priv_total, dtype=np.int64) - np.repeat(np.cumsum(p_lens) - p_lens, p_lens)
        v_p_dst = v_starts[p_row] + h_lens[p_row] + p_loc
    else:
        v_p_dst = np.zeros(0, dtype=np.int64)

    def _to_t(arr: np.ndarray) -> Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory() if use_pin else t

    return CriticPackedMeta(
        trunk_meta=t_meta,
        trunk_max_seqlen=trunk_max_seqlen,
        v_cu_seqlens=_to_t(v_cu),
        v_max_seqlen=v_max_seqlen,
        v_n_total=v_n_total,
        v_n_priv_total=v_n_priv_total,
        v_h_dst=_to_t(v_h_dst),
        v_p_src_flat=_to_t(p_src_flat),
        v_p_dst=_to_t(v_p_dst),
        v_global_idx=_to_t(v_starts),
    )


def _run_block_packed_with_seat_film(
    blk: nn.Module,
    film: nn.Linear,
    x: Tensor,
    attn: Varlen,
    seat_oh: Tensor,
    tok_b: Tensor,
) -> Tensor:
    """Run `ppo.e2e.net.Block.forward_packed` with zero-init seat-count FiLM `(1 + s) * RMSNorm(x) + b`."""
    n, d = x.shape
    s1, b1, s2, b2 = film(seat_oh.to(film.weight.dtype)).to(x.dtype).chunk(4, dim=-1)
    h1 = blk.n1(x)
    h1 = h1 + h1 * s1[tok_b] + b1[tok_b]
    q, k, v = blk.qkv(h1).view(n, 3, blk.heads, d // blk.heads).unbind(1)
    x = x + blk.out(attn(q, k, v).reshape(n, d))
    h2 = blk.n2(x)
    h2 = h2 + h2 * s2[tok_b] + b2[tok_b]
    return x + blk.w2(F.silu(blk.w1(h2)) * blk.v(h2))


def _eval_critic_value_head_packed(
    critic: CentralizedTeamCritic,
    x_pack: Tensor,
    e_priv: Tensor,
    is_combat: Tensor,
    *,
    v_cu: Tensor,
    v_max_seqlen: int,
    v_n_total: int,
    v_h_dst: Tensor,
    v_p_src_flat: Tensor,
    v_p_dst: Tensor,
    v_n_priv_total: int,
    v_global_idx: Tensor,
    varlen_mode: str = "auto",
    sync_free: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Evaluate `CentralizedTeamCritic` scalar OR HL-Gauss value head 100% PACKED via `Varlen`.

    Avoids unpacking `[N_valid, D] -> [B, T_tr, D]` and avoids padded boolean-mask SDPA
    (which disables FlashAttention), dispatching directly to `Block.forward_query(..., Varlen)`!
    """
    B = int(v_global_idx.shape[0])
    d = int(x_pack.shape[1])
    if v_n_priv_total > 0:
        z = x_pack.new_zeros((v_n_total, d))
        z = z.index_copy(0, v_h_dst, x_pack)
        p_flat = e_priv.reshape(-1, d)[v_p_src_flat].to(x_pack.dtype)
        z = z.index_copy(0, v_p_dst, p_flat)
    else:
        z = x_pack

    val_mod = critic.encoder.value
    if len(val_mod.blocks) > 1:
        full_attn = Varlen(v_cu, v_cu, v_max_seqlen, v_max_seqlen, v_n_total, v_n_total, mode=varlen_mode)
        for blk in val_mod.blocks[:-1]:
            z = blk.forward_packed(z, full_attn)
    if len(val_mod.blocks) >= 1:
        one = torch.arange(B + 1, dtype=torch.int32, device=z.device)
        q_attn = Varlen(one, v_cu, 1, v_max_seqlen, B, v_n_total, mode=varlen_mode)
        z0 = val_mod.blocks[-1].forward_query(z, v_global_idx, q_attn)
    else:
        z0 = z[v_global_idx]

    if critic.value_bins <= 0:
        with torch.autocast(z0.device.type, enabled=False):
            hs = val_mod.norm(z0.float())
            v_cf = F.linear(hs, val_mod.v_combat.weight.float(), val_mod.v_combat.bias.float()).squeeze(-1)
            v_rf = F.linear(hs, val_mod.v_run.weight.float(), val_mod.v_run.bias.float()).squeeze(-1)
            raw_val = torch.where(is_combat, v_cf, v_rf)
            if critic.value_norm is not None:
                return (
                    critic.value_norm.denormalize(raw_val, sync_free=sync_free),
                    critic.value_norm.denormalize(v_cf, sync_free=sync_free),
                    critic.value_norm.denormalize(v_rf, sync_free=sync_free),
                    None,
                )
            return raw_val, v_cf, v_rf, None

    assert critic.v_combat_dist is not None and critic.v_run_dist is not None
    with torch.autocast(z0.device.type, enabled=False):
        hs = val_mod.norm(z0.float())
        logits_c = F.linear(hs, critic.v_combat_dist.weight.float(), critic.v_combat_dist.bias.float())
        logits_r = F.linear(hs, critic.v_run_dist.weight.float(), critic.v_run_dist.bias.float())
        centers = critic.val_centers.to(device=hs.device, dtype=torch.float32)
        v_cf = (F.softmax(logits_c, dim=-1) * centers).sum(dim=-1)
        v_rf = (F.softmax(logits_r, dim=-1) * centers).sum(dim=-1)
        value_logits = torch.where(is_combat.unsqueeze(-1), logits_c, logits_r)
        value = torch.where(is_combat, v_cf, v_rf)
    return value, v_cf, v_rf, value_logits


def forward_mp_student_packed(
    student: MultiSeatSpireStudent,
    batch: Batch,
    mp_extras: MultiSeatExtras | None = None,
    *,
    meta: MpPackedMeta | None = None,
    bf16: bool | None = None,
    varlen_mode: str = "auto",
    split_heads_by_combat: bool = True,
    sync_free: bool = False,
    return_hidden_after_layer: int | None = None,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
    """Policy-only packed Varlen forward for `MultiSeatSpireStudent`.

    Returns `(logits, logp, is_combat)` with fp32 `logits` of shape `[B, A]` (no WAIT slot)
    or `[B, A + 1]` (when `mp_extras.wait_legal` is provided and `use_wait_action=True`).
    When `return_hidden_after_layer` is set (e.g. `4` for experimental shared-trunk critic),
    returns `(logits, logp, is_combat, shared_trunk_pack)`.

    On pure 1-seat inputs (`_is_solo_fast_path`) without `return_hidden_after_layer`, delegates
    directly to `forward_student_packed` for zero overhead and exact solo equivalence.
    """
    if return_hidden_after_layer is None and student._is_solo_fast_path(batch, mp_extras, sync_free=sync_free):
        solo_meta: PackedMeta | None = None
        if meta is not None and meta.n_comm_total == 0:
            solo_meta = PackedMeta(
                cu_seqlens=meta.cu_seqlens,
                max_seqlen=meta.max_seqlen,
                n_valid_total=meta.n_valid_total,
                n_base_total=meta.n_base_total,
                n_pow_total=meta.n_pow_total,
                base_src_flat=meta.base_src_flat,
                base_dst=meta.base_dst,
                pow_kid_idx=meta.pow_kid_idx,
                pow_dst=meta.pow_dst,
                tok_to_packed=meta.tok_to_packed,
                global_packed_idx=meta.global_packed_idx,
                act_valid_flat=meta.act_valid_flat,
                act_row=meta.act_row,
                cmb_act_pos=meta.cmb_act_pos,
                ooc_act_pos=meta.ooc_act_pos,
            )
        return forward_student_packed(
            student.base,
            student._sanitize_batch_for_base(batch, sync_free=sync_free),
            meta=solo_meta,
            bf16=bf16,
            varlen_mode=varlen_mode,
            split_heads_by_combat=split_heads_by_combat,
        )

    assert mp_extras is not None
    base = student.base
    tok_mask: Tensor = batch["tok_mask"]
    act_mask: Tensor = batch["act_mask"]
    dev = tok_mask.device
    B, T = tok_mask.shape
    A = int(act_mask.shape[1])
    BT = B * T
    d = base.cfg.dim

    with base._autocast(dev, bf16):
        if meta is not None:
            # Zero-sync direct packed front-end (no dense [B, P_max, D], no nonzero, no .item()!)
            enc: dict[str, Any] = student._encode_trunk_input_mp(
                batch, mp_extras, sync_free=sync_free, skip_power_pad=True
            )
            P_tok: Tensor = enc["P_tok"]
            P_v0: Tensor = enc["P_v0"]
            k0: int = enc["k0"]
            tok_rel_seat: Tensor = enc["tok_rel_seat"]
            table: Tensor = enc["table"]
            R: Tensor = enc["R"]

            h_base_valid = base.in_norm(P_tok[meta.base_src_flat])
            x_pack = h_base_valid.new_zeros((meta.n_valid_total, d))
            x_pack = x_pack.index_copy(0, meta.base_dst, h_base_valid)

            if base.cfg.promote_powers and base.power_owner_proj is not None and meta.n_pow_total > 0:
                pow_owner = R[k0 + meta.pow_kid_idx, 0]
                pow_vec = P_v0[k0 + meta.pow_kid_idx] + base.power_owner_proj(P_tok[pow_owner])
                if student.mp_cfg.use_rel_seat:
                    pow_vec = pow_vec + student.rel_seat_emb(tok_rel_seat[pow_owner]).to(pow_vec.dtype)
                pow_vec = base.in_norm(pow_vec).to(x_pack.dtype)
                x_pack = x_pack.index_copy(0, meta.pow_dst, pow_vec)

            if student.mp_cfg.use_comm and meta.n_comm_total > 0:
                comm_x, _comm_m = student._encode_comm_tokens(mp_extras, table, x_pack.dtype)
                if comm_x is not None:
                    comm_valid = comm_x.reshape(-1, d)[meta.comm_src_flat].to(x_pack.dtype)
                    x_pack = x_pack.index_copy(0, meta.comm_dst, comm_valid)

            cu = meta.cu_seqlens
            max_seqlen = meta.max_seqlen
            n_tok_pack = meta.n_valid_total
            tok_b = meta.tok_b_packed
            tok_to_packed = meta.tok_to_packed
            global_packed_idx = meta.global_packed_idx
            eff_act_mask = act_mask if mp_extras.seat_action_mask is None else (act_mask & mp_extras.seat_action_mask)
            act_valid_flat = meta.act_valid_flat
            act_row = meta.act_row
            n_act_valid = meta.n_act_valid
        else:
            enc = student._encode_trunk_input_mp(batch, mp_extras, sync_free=sync_free)
            x_tr: Tensor = enc["x_tr"]      # [B, T_tr, D]
            tr_mask: Tensor = enc["tr_mask"]  # [B, T_tr]
            T_tr = int(x_tr.shape[1])

            lens = tr_mask.sum(dim=1).to(torch.int32)
            cu = torch.zeros(B + 1, dtype=torch.int32, device=dev)
            torch.cumsum(lens, dim=0, out=cu[1:])
            max_seqlen = int(lens.max().item())

            flat_valid = torch.nonzero(tr_mask.reshape(-1), as_tuple=False).squeeze(-1)
            x_pack = x_tr.reshape(B * T_tr, d)[flat_valid]
            tok_b = flat_valid // T_tr
            n_tok_pack = int(x_pack.shape[0])

            base_in_tr = (torch.arange(B, device=dev)[:, None] * T_tr + torch.arange(T, device=dev)[None, :]).reshape(-1)
            tr_to_pack = torch.zeros(B * T_tr, dtype=torch.long, device=dev)
            tr_to_pack[flat_valid] = torch.arange(n_tok_pack, dtype=torch.long, device=dev)
            tok_to_packed = tr_to_pack[base_in_tr]
            global_packed_idx = cu[:-1].long()
            eff_act_mask = act_mask if mp_extras.seat_action_mask is None else (act_mask & mp_extras.seat_action_mask)
            act_valid_flat = torch.nonzero(eff_act_mask.reshape(-1), as_tuple=False).squeeze(-1)
            act_row = act_valid_flat // A
            n_act_valid = int(act_valid_flat.numel())
            R = enc["R"]

        # Seat-count FiLM indicator [n==2, n==3, n==4] (all zeros for n==1)
        ns = mp_extras.n_seats.long()
        seat_oh = torch.stack([(ns == 2), (ns == 3), (ns == 4)], dim=-1).float()
        if mp_extras.has_mp is not None:
            use_film = student.mp_cfg.use_seat_count_film and bool(mp_extras.has_mp)
        elif sync_free:
            use_film = bool(student.mp_cfg.use_seat_count_film)
        else:
            use_film = student.mp_cfg.use_seat_count_film and bool((ns > 1).any())

        attn = Varlen(cu, cu, max_seqlen, max_seqlen, n_tok_pack, n_tok_pack, mode=varlen_mode)
        x = x_pack
        captured_hidden: Tensor | None = None
        for l_idx, blk in enumerate(base.blocks):
            if use_film:
                x = _run_block_packed_with_seat_film(blk, student.seat_film[l_idx], x, attn, seat_oh, tok_b)
            else:
                x = blk.forward_packed(x, attn)
            if return_hidden_after_layer is not None and (l_idx + 1) == int(return_hidden_after_layer):
                captured_hidden = x
        h_pack = base.norm(x)

        post_global: Tensor | None = enc["post_global"]
        if post_global is not None:
            h_pack = h_pack.index_add(0, global_packed_idx, post_global.to(h_pack.dtype))

        a0: int = enc["a0"]
        N: int = enc["N"]
        P_act: Tensor = enc["P_act"]
        is_combat: Tensor = enc["is_combat"]
        h_state = h_pack[global_packed_idx]  # [B, D]

        logits_flat = torch.full((B * A,), float("-inf"), dtype=torch.float32, device=dev)
        if n_act_valid > 0:
            ra_valid = R[a0:N][act_valid_flat]  # [N_act_valid, 3]
            ra_flat = ra_valid.reshape(-1)
            valid_ref = ra_flat < BT
            safe_base = torch.where(valid_ref, ra_flat, torch.zeros_like(ra_flat))
            packed_ref_idx = tok_to_packed[safe_base]
            refs_valid = _take(h_pack, packed_ref_idx, valid_ref).view(n_act_valid, 3 * d)
            h_opt_valid = base.act_norm(P_act[act_valid_flat].to(h_pack.dtype) + base.act_refs(refs_valid))
            e_kind_valid = base.kind(enc["act_kind"].reshape(-1)[act_valid_flat])

            def _score_heads(h_o: Tensor, h_s: Tensor, e_k: Tensor) -> Tensor:
                if not split_heads_by_combat:
                    zc = base.head_combat.forward_packed(h_o, h_s, e_k, act_row)
                    zo = base.head_ooc.forward_packed(h_o, h_s, e_k, act_row)
                    return torch.where(is_combat[act_row], zc, zo).float()
                if meta is not None and (meta.n_act_cmb + meta.n_act_ooc == n_act_valid):
                    if meta.n_act_ooc == 0:
                        return base.head_combat.forward_packed(h_o, h_s, e_k, act_row).float()
                    if meta.n_act_cmb == 0:
                        return base.head_ooc.forward_packed(h_o, h_s, e_k, act_row).float()
                    z_out = torch.empty(n_act_valid, dtype=torch.float32, device=dev)
                    z_out = z_out.index_copy(
                        0,
                        meta.cmb_act_pos,
                        base.head_combat.forward_packed(
                            h_o[meta.cmb_act_pos], h_s, e_k[meta.cmb_act_pos], act_row[meta.cmb_act_pos]
                        ).float(),
                    )
                    z_out = z_out.index_copy(
                        0,
                        meta.ooc_act_pos,
                        base.head_ooc.forward_packed(
                            h_o[meta.ooc_act_pos], h_s, e_k[meta.ooc_act_pos], act_row[meta.ooc_act_pos]
                        ).float(),
                    )
                    return z_out
                z_out = torch.empty(act_row.shape[0], dtype=torch.float32, device=dev)
                act_is_cmb = is_combat[act_row]
                cmb_idx = torch.nonzero(act_is_cmb, as_tuple=False).squeeze(-1)
                ooc_idx = torch.nonzero(~act_is_cmb, as_tuple=False).squeeze(-1)
                if cmb_idx.numel() > 0:
                    z_out = z_out.index_copy(
                        0,
                        cmb_idx,
                        base.head_combat.forward_packed(h_o[cmb_idx], h_s, e_k[cmb_idx], act_row[cmb_idx]).float(),
                    )
                if ooc_idx.numel() > 0:
                    z_out = z_out.index_copy(
                        0,
                        ooc_idx,
                        base.head_ooc.forward_packed(h_o[ooc_idx], h_s, e_k[ooc_idx], act_row[ooc_idx]).float(),
                    )
                return z_out

            if base.cfg.fp32_heads:
                with torch.autocast(dev.type, enabled=False):
                    z_valid = _score_heads(h_opt_valid.float(), h_state.float(), e_kind_valid.float())
            else:
                z_valid = _score_heads(h_opt_valid, h_state, e_kind_valid)
            logits_flat = logits_flat.index_copy(0, act_valid_flat, z_valid.float())

        logits = logits_flat.view(B, A).masked_fill(~eff_act_mask, float("-inf"))

        # Optional WAIT slot at index A (M2; off for M1)
        if student.mp_cfg.use_wait_action and mp_extras.wait_legal is not None:
            ss_idx: Tensor = enc["self_seat_tok_idx"]  # [B]
            ss_base_flat = torch.arange(B, device=dev) * T + ss_idx
            h_self_seat = h_pack[tok_to_packed[ss_base_flat]]  # [B, D]
            h_wait = student.wait_opt_emb.to(h_state.dtype).unsqueeze(0) + student.wait_opt_proj(
                torch.cat([h_state, h_self_seat], dim=-1).to(student.wait_opt_proj.weight.dtype)
            ).to(h_state.dtype)
            if student.mp_cfg.use_wait_state_features:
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
                w_feats = torch.cat([w_streak, w_rel, w_act_allies], dim=-1)
                h_wait = h_wait + student.wait_feat_proj(w_feats.to(student.wait_feat_proj.weight.dtype)).to(
                    h_state.dtype
                )
            if student.mp_cfg.use_coop_summary_features:
                ws_f = enc["wait_synergy_feats"]  # [B, 4] (exact 0 for 1-seat)
                h_wait = h_wait + student.wait_synergy_proj(ws_f.to(student.wait_synergy_proj.weight.dtype)).to(
                    h_state.dtype
                )
            e_wait_k = student.wait_kind_emb.to(h_state.dtype).view(1, 1, d).expand(B, 1, d)
            if base.cfg.fp32_heads:
                with torch.autocast(dev.type, enabled=False):
                    z_wait = base.head_combat(h_wait[:, None, :].float(), h_state.float(), e_wait_k.float())
            else:
                z_wait = base.head_combat(h_wait[:, None, :], h_state, e_wait_k)
            z_wait = (z_wait.float() + student.wait_logit_bias.float()).masked_fill(
                ~mp_extras.wait_legal[:, None], float("-inf")
            )
            logits = torch.cat([logits, z_wait], dim=1)

    logp = torch.log_softmax(logits.float(), dim=-1)
    if return_hidden_after_layer is not None:
        assert captured_hidden is not None
        shared_pack = {
            "x_bottom": captured_hidden.detach(),
            "cu_seqlens": cu,
            "max_seqlen": max_seqlen,
            "n_tok_pack": n_tok_pack,
            "global_packed_idx": global_packed_idx,
            "is_combat": is_combat,
            "B": B,
            "d": d,
        }
        return logits, logp, is_combat, shared_pack
    return logits, logp, is_combat


def forward_team_critic_packed(
    critic: CentralizedTeamCritic,
    team_batch: Batch,
    critic_extras: TeamCriticExtras | None = None,
    *,
    meta: CriticPackedMeta | None = None,
    bf16: bool | None = None,
    varlen_mode: str = "auto",
    sync_free: bool = False,
    shared_trunk_pack: dict[str, Any] | None = None,
) -> CriticOut:
    """Packed Varlen forward for `CentralizedTeamCritic` (matches `critic.forward` exactly).

    When `meta` (`CriticPackedMeta`) is provided, runs BOTH `encoder.blocks` AND `ValueModule`
    100% packed via `Varlen` with ZERO GPU-CPU syncs and ZERO dense `[B, T_tr, D]` unpack.
    When `shared_trunk_pack` is provided (opt-in `--critic-share-actor-trunk`, requires
    `freeze_backbone=True`), skips `encode_trunk_input` and the bottom `(L - K)` frozen blocks
    by reusing `shared_trunk_pack["x_bottom"].detach()` with strict gradient isolation.
    """
    dev = team_batch["tok_mask"].device
    safe_team_batch = critic._sanitize_team_batch(team_batch, sync_free=sync_free)
    with critic.encoder._autocast(dev, bf16):
        if shared_trunk_pack is not None:
            # Experimental detached bottom-(L-K) trunk reuse (strictly 0 gradient into Actor!).
            n_blocks = len(critic.encoder.blocks)
            unfreeze_k = max(0, min(int(getattr(critic, "unfreeze_top_k", 0)), n_blocks))
            n_frozen = n_blocks - unfreeze_k
            x = shared_trunk_pack["x_bottom"].detach()
            cu: Tensor = shared_trunk_pack["cu_seqlens"]
            max_seqlen = int(shared_trunk_pack["max_seqlen"])
            n_tok_pack = int(shared_trunk_pack["n_tok_pack"])
            global_packed_idx: Tensor = shared_trunk_pack["global_packed_idx"]
            is_combat: Tensor = shared_trunk_pack["is_combat"]
            B = int(shared_trunk_pack["B"])
            d = int(shared_trunk_pack["d"])

            attn = Varlen(cu, cu, max_seqlen, max_seqlen, n_tok_pack, n_tok_pack, mode=varlen_mode)
            for blk in critic.encoder.blocks[n_frozen:]:
                x = blk.forward_packed(x, attn)
            if unfreeze_k == 0:
                x = x.detach()

            g_delta = critic._critic_global_delta(safe_team_batch, critic_extras, x.dtype)
            x_post = x.index_add(0, global_packed_idx, g_delta.to(x.dtype))
            e_priv, p_mask = critic._encode_priv_opt_tokens(critic_extras, B, d, x_post.dtype, x_post.device)

            if p_mask.shape[1] == 0:
                v_cu = cu
                v_max = max_seqlen
                v_n_total = n_tok_pack
                v_h_dst = torch.arange(n_tok_pack, dtype=torch.long, device=dev)
                v_p_src = torch.empty(0, dtype=torch.long, device=dev)
                v_p_dst = torch.empty(0, dtype=torch.long, device=dev)
                v_n_priv = 0
                v_g_idx = global_packed_idx
            else:
                h_lens = cu.diff().long()
                p_lens = p_mask.sum(dim=1).long()
                v_lens = h_lens + p_lens
                v_cu = torch.zeros(B + 1, dtype=torch.int32, device=dev)
                torch.cumsum(v_lens.to(torch.int32), dim=0, out=v_cu[1:])
                v_g_idx = v_cu[:-1].long()
                v_max = int(v_lens.max().item())
                v_n_total = int(v_cu[-1].item())
                h_row = torch.repeat_interleave(torch.arange(B, device=dev), h_lens, output_size=n_tok_pack)
                h_loc = torch.arange(n_tok_pack, device=dev) - cu[h_row].long()
                v_h_dst = v_g_idx[h_row] + h_loc
                v_p_src = torch.nonzero(p_mask.reshape(-1), as_tuple=False).squeeze(-1)
                v_n_priv = int(v_p_src.numel())
                p_row = v_p_src // int(p_mask.shape[1])
                p_starts = torch.cumsum(p_lens, dim=0) - p_lens
                p_loc = torch.arange(v_n_priv, device=dev) - p_starts[p_row]
                v_p_dst = v_g_idx[p_row] + h_lens[p_row] + p_loc

            value, v_combat, v_run, value_logits = _eval_critic_value_head_packed(
                critic,
                x_post,
                e_priv,
                is_combat,
                v_cu=v_cu,
                v_max_seqlen=v_max,
                v_n_total=v_n_total,
                v_h_dst=v_h_dst,
                v_p_src_flat=v_p_src,
                v_p_dst=v_p_dst,
                v_n_priv_total=v_n_priv,
                v_global_idx=v_g_idx,
                varlen_mode=varlen_mode,
                sync_free=sync_free,
            )
            with torch.autocast(x_post.device.type, enabled=False):
                h0 = critic.encoder.norm(x_post[global_packed_idx].float())
                pwin_logit = F.linear(h0, critic.pwin_head.weight, critic.pwin_head.bias).squeeze(-1)
        elif meta is not None and critic.freeze_backbone:
            # Zero-sync, zero-unpack packed path for frozen-bottom / top-K unfrozen Critic!
            n_blocks = len(critic.encoder.blocks)
            unfreeze_k = max(0, min(int(getattr(critic, "unfreeze_top_k", 0)), n_blocks))
            n_frozen = n_blocks - unfreeze_k
            t_meta = meta.trunk_meta
            with torch.no_grad():
                enc = encode_frontend_packed(critic.encoder, safe_team_batch, t_meta)
                x_pack: Tensor = enc["x_pack"]
                B = int(enc["B"])
                d = int(x_pack.shape[1])
                cu = t_meta.cu_seqlens
                max_seqlen = meta.trunk_max_seqlen
                n_tok_pack = t_meta.n_valid_total
                attn = Varlen(cu, cu, max_seqlen, max_seqlen, n_tok_pack, n_tok_pack, mode=varlen_mode)
                x = x_pack
                for blk in critic.encoder.blocks[:n_frozen]:
                    x = blk.forward_packed(x, attn)

            x = x.detach()
            for blk in critic.encoder.blocks[n_frozen:]:
                x = blk.forward_packed(x, attn)
            if unfreeze_k == 0:
                x = x.detach()

            g_delta = critic._critic_global_delta(safe_team_batch, critic_extras, x.dtype)
            x_post = x.index_add(0, t_meta.global_packed_idx, g_delta.to(x.dtype))
            e_priv, _p_mask = critic._encode_priv_opt_tokens(critic_extras, B, d, x_post.dtype, x_post.device)
            is_combat = enc["is_combat"]
            value, v_combat, v_run, value_logits = _eval_critic_value_head_packed(
                critic,
                x_post,
                e_priv,
                is_combat,
                v_cu=meta.v_cu_seqlens,
                v_max_seqlen=meta.v_max_seqlen,
                v_n_total=meta.v_n_total,
                v_h_dst=meta.v_h_dst,
                v_p_src_flat=meta.v_p_src_flat,
                v_p_dst=meta.v_p_dst,
                v_n_priv_total=meta.v_n_priv_total,
                v_global_idx=meta.v_global_idx,
                varlen_mode=varlen_mode,
                sync_free=sync_free,
            )
            with torch.autocast(x_post.device.type, enabled=False):
                h0 = critic.encoder.norm(x_post[t_meta.global_packed_idx].float())
                pwin_logit = F.linear(h0, critic.pwin_head.weight, critic.pwin_head.bias).squeeze(-1)
        elif meta is not None and not critic.freeze_backbone:
            # Zero-sync, zero-unpack packed path for fully unfrozen Critic!
            t_meta = meta.trunk_meta
            enc = encode_frontend_packed(critic.encoder, safe_team_batch, t_meta)
            x_base: Tensor = enc["x_pack"]
            B = int(enc["B"])
            d = int(x_base.shape[1])
            g_delta = critic._critic_global_delta(safe_team_batch, critic_extras, x_base.dtype)
            x_base = x_base.index_add(0, t_meta.global_packed_idx, g_delta.to(x_base.dtype))
            p_tok, _p_mask = critic._encode_priv_opt_tokens(critic_extras, B, d, x_base.dtype, x_base.device)
            if meta.v_n_priv_total > 0:
                x_pack = x_base.new_zeros((meta.v_n_total, d))
                x_pack = x_pack.index_copy(0, meta.v_h_dst, x_base)
                x_pack = x_pack.index_copy(0, meta.v_p_dst, p_tok.reshape(-1, d)[meta.v_p_src_flat].to(x_base.dtype))
            else:
                x_pack = x_base

            attn = Varlen(
                meta.v_cu_seqlens, meta.v_cu_seqlens, meta.v_max_seqlen, meta.v_max_seqlen,
                meta.v_n_total, meta.v_n_total, mode=varlen_mode,
            )
            x = x_pack
            for blk in critic.encoder.blocks:
                x = blk.forward_packed(x, attn)

            is_combat = enc["is_combat"]
            empty_priv = x.new_zeros((B, 0, d))
            empty_idx = torch.empty(0, dtype=torch.long, device=dev)
            value, v_combat, v_run, value_logits = _eval_critic_value_head_packed(
                critic,
                x,
                empty_priv,
                is_combat,
                v_cu=meta.v_cu_seqlens,
                v_max_seqlen=meta.v_max_seqlen,
                v_n_total=meta.v_n_total,
                v_h_dst=torch.arange(meta.v_n_total, dtype=torch.long, device=dev),
                v_p_src_flat=empty_idx,
                v_p_dst=empty_idx,
                v_n_priv_total=0,
                v_global_idx=meta.v_global_idx,
                varlen_mode=varlen_mode,
                sync_free=sync_free,
            )
            with torch.autocast(x.device.type, enabled=False):
                h0 = critic.encoder.norm(x[meta.v_global_idx].float())
                pwin_logit = F.linear(h0, critic.pwin_head.weight, critic.pwin_head.bias).squeeze(-1)
        elif critic.freeze_backbone:
            # Legacy path (default when meta=None)
            n_blocks = len(critic.encoder.blocks)
            unfreeze_k = max(0, min(int(getattr(critic, "unfreeze_top_k", 0)), n_blocks))
            n_frozen = n_blocks - unfreeze_k
            with torch.no_grad():
                enc = critic.encoder.encode_trunk_input(safe_team_batch)
                x_tr: Tensor = enc["x_tr"]
                tr_mask: Tensor = enc["tr_mask"]
                B, T_tr, d = x_tr.shape

                lens = tr_mask.sum(dim=1).to(torch.int32)
                cu = torch.zeros(B + 1, dtype=torch.int32, device=dev)
                torch.cumsum(lens, dim=0, out=cu[1:])
                max_seqlen = int(lens.max().item())

                flat_valid = torch.nonzero(tr_mask.reshape(-1), as_tuple=False).squeeze(-1)
                x_pack = x_tr.reshape(B * T_tr, d)[flat_valid]
                n_tok_pack = int(x_pack.shape[0])

                attn = Varlen(cu, cu, max_seqlen, max_seqlen, n_tok_pack, n_tok_pack, mode=varlen_mode)
                x = x_pack
                for blk in critic.encoder.blocks[:n_frozen]:
                    x = blk.forward_packed(x, attn)

            x = x.detach()
            for blk in critic.encoder.blocks[n_frozen:]:
                x = blk.forward_packed(x, attn)

            x_dense = x.new_zeros(B * T_tr, d)
            x_dense.index_copy_(0, flat_valid, x)
            x_dense = x_dense.view(B, T_tr, d)
            if unfreeze_k == 0:
                x_dense = x_dense.detach()

            g_delta = critic._critic_global_delta(safe_team_batch, critic_extras, x_dense.dtype)
            x_post = torch.cat([(x_dense[:, 0] + g_delta).unsqueeze(1), x_dense[:, 1:]], dim=1)
            e_priv, p_mask = critic._encode_priv_opt_tokens(critic_extras, B, d, x_dense.dtype, x_dense.device)
            is_combat = enc["is_combat"]
            value, v_combat, v_run, value_logits = critic._eval_value_head(
                x_post, ~tr_mask, e_priv, ~p_mask, is_combat
            )
            with torch.autocast(x_dense.device.type, enabled=False):
                h0 = critic.encoder.norm(x_post[:, 0].float())
                pwin_logit = F.linear(h0, critic.pwin_head.weight, critic.pwin_head.bias).squeeze(-1)
        else:
            enc = critic.encoder.encode_trunk_input(safe_team_batch)
            x_tr = enc["x_tr"]
            tr_mask = enc["tr_mask"]
            B, _T_tr0, d = x_tr.shape

            g_delta = critic._critic_global_delta(safe_team_batch, critic_extras, x_tr.dtype)
            x_tr = torch.cat([(x_tr[:, 0] + g_delta).unsqueeze(1), x_tr[:, 1:]], dim=1)

            p_tok, p_mask = critic._encode_priv_opt_tokens(critic_extras, B, d, x_tr.dtype, x_tr.device)
            if p_tok.shape[1] > 0:
                x_tr = torch.cat([x_tr, p_tok], dim=1)
                tr_mask = torch.cat([tr_mask, p_mask], dim=1)

            T_tr = int(x_tr.shape[1])
            lens = tr_mask.sum(dim=1).to(torch.int32)
            cu = torch.zeros(B + 1, dtype=torch.int32, device=dev)
            torch.cumsum(lens, dim=0, out=cu[1:])
            max_seqlen = int(lens.max().item())

            flat_valid = torch.nonzero(tr_mask.reshape(-1), as_tuple=False).squeeze(-1)
            x_pack = x_tr.reshape(B * T_tr, d)[flat_valid]
            n_tok_pack = int(x_pack.shape[0])

            attn = Varlen(cu, cu, max_seqlen, max_seqlen, n_tok_pack, n_tok_pack, mode=varlen_mode)
            x = x_pack
            for blk in critic.encoder.blocks:
                x = blk.forward_packed(x, attn)

            x_dense = x.new_zeros(B * T_tr, d)
            x_dense.index_copy_(0, flat_valid, x)
            x_dense = x_dense.view(B, T_tr, d)

            e_priv = x_dense.new_zeros(B, 0, d)
            ppad = torch.zeros(B, 0, dtype=torch.bool, device=x_dense.device)
            is_combat = enc["is_combat"]
            value, v_combat, v_run, value_logits = critic._eval_value_head(
                x_dense, ~tr_mask, e_priv, ppad, is_combat
            )
            with torch.autocast(x_dense.device.type, enabled=False):
                h0 = critic.encoder.norm(x_dense[:, 0].float())
                pwin_logit = F.linear(h0, critic.pwin_head.weight, critic.pwin_head.bias).squeeze(-1)

    return CriticOut(
        value=value,
        pwin_logit=pwin_logit.float(),
        v_combat=v_combat,
        v_run=v_run,
        value_logits=value_logits,
    )


__all__ = [
    "CriticPackedMeta",
    "MpPackedMeta",
    "PackedMeta",
    "compute_native_jsd_loss_nosync",
    "ema_update_foreach",
    "forward_mp_student_packed",
    "forward_student_packed",
    "forward_team_critic_packed",
    "precompute_critic_packed_meta",
    "precompute_mp_packed_meta",
    "precompute_packed_meta",
    "teacher_probs_from_logits_nosync",
]
