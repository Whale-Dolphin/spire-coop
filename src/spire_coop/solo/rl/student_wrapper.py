"""RL wrapper for `SpireToE2EStudent` supporting the SpireNet PPO recipe:
  - HL-Gauss 51-bin distributional value head (`[-0.5, 2.5], sigma=0.05`) with zero-init and
    exponential-family scalar-to-HL-Gauss migration (`spire.hlgauss_migration` math)
  - Auxiliary heads (`pwin_head`, `floors_head`, `hp_head`) on ValueModule pooled representation
  - Critic trunk partial unfreezing (`critic_mode`: `'top_k_split'` | `'shared'` | `'decoupled'`,
    `critic_unfreeze_top_k`) so critic only adapts top layers with zero policy trunk corruption
  - Optional scalar `ValueNorm` (when `value_bins == 0`)
  - Optional `torch.compile` switch (default OFF)
  - `TeacherWithValueRunner` exposing teacher `(logits, value, pwin_logit)` with zero extra compute
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from spire_coop.models.backbone import Varlen
from spire.actor import packed_layout, packed_views
from spire.model import SpireNet, _take
from spire.tokenize import Batch, BatchShape, Sample, SampleBlock, Tokenizer

from spire_coop.models.packed import (
    PackedMeta,
    _build_packed_from_enc,
    encode_frontend_packed,
)
from spire_coop.solo.rl.ppo_math import (
    DEFAULT_HLGAUSS_SIGMA,
    DEFAULT_HLGAUSS_VMAX,
    DEFAULT_HLGAUSS_VMIN,
    ValueNorm,
    scale_grad,
)
from spire_coop.runtime.shared_teacher_graph import (
    CAPTURE_LOCK,
    SharedGraphPool,
    SharedPoolFixedBucketTeacherRunner,
    _CapturedBucket,
)
from spire_coop.models.solo_student import (
    STUDENT_FORMAT,
    SpireToE2EStudent,
    StudentConfig,
    apply_cycle_ban_mask,
    export_vocab_registry,
)


class StudentRLOut(NamedTuple):
    """Forward outputs of `StudentRLWrapper` (all fp32)."""

    logits: Tensor                  # [B, A], -inf off legal act_mask
    logp: Tensor                    # [B, A], log-softmax over legal actions
    v_combat: Tensor                # [B]
    v_run: Tensor                   # [B]
    value: Tensor                   # [B]: v_combat if is_combat else v_run
    pwin_logit: Tensor              # [B]: win probability logit from ValueModule pooled rep
    is_combat: Tensor               # [B] bool
    value_logits: Tensor | None = None  # [B, K] HL-Gauss bin logits when value_bins > 0 else None
    floors_pred: Tensor | None = None   # [B] predicted remaining floors / floors_scale
    hp_pred: Tensor | None = None       # [B] predicted post-combat team HP fraction


def _hlgauss_init_sigma(vmin: float, vmax: float, sigma: float) -> float:
    return max(float(sigma), min(0.10, (float(vmax) - float(vmin)) / 30.0))


def _project_scalar_linear_to_hlgauss(
    src_linear: nn.Linear,
    dst_linear: nn.Linear,
    centers: Tensor,
    vmin: float,
    vmax: float,
    init_sigma: float,
) -> None:
    """Exact exponential-family Gaussian projection from `spire/hlgauss_migration.py:85-94`."""
    with torch.no_grad():
        w_out = src_linear.weight.detach().to(torch.float64)  # (1, d)
        b_out = float(src_linear.bias.detach().to(torch.float64).item()) if src_linear.bias is not None else 0.0
        c = centers.detach().to(device=w_out.device, dtype=torch.float64)  # (K,)
        v0 = float(min(max(b_out, vmin), vmax))
        u = c - v0
        inv_var = 1.0 / (float(init_sigma) ** 2)
        w_dist = (u * inv_var).unsqueeze(1) * w_out  # (K, d)
        b_dist = (u * inv_var) * (b_out - v0) - 0.5 * (u * u) * inv_var  # (K,)
        dst_linear.weight.copy_(w_dist.to(dst_linear.weight.dtype))
        if dst_linear.bias is not None:
            dst_linear.bias.copy_(b_dist.to(dst_linear.bias.dtype))


class StudentRLWrapper(nn.Module):
    """Wraps `SpireToE2EStudent` with SpireNet RL heads (`val_dist_*` HL-Gauss 51-bin,
    `pwin_head`, `floors_head`, `hp_head`), configurable critic trunk partial unfreezing
    (`shared` | `top_k_split` | `decoupled`), optional `ValueNorm` (scalar mode), and
    optional `torch.compile`.
    """

    def __init__(
        self,
        student: SpireToE2EStudent,
        *,
        value_bins: int = 0,
        value_vmin: float = DEFAULT_HLGAUSS_VMIN,
        value_vmax: float = DEFAULT_HLGAUSS_VMAX,
        value_sigma: float = DEFAULT_HLGAUSS_SIGMA,
        critic_mode: str = "shared",
        critic_unfreeze_top_k: int = 0,
        use_value_norm: bool = False,
        zero_init_value_head: bool = False,
    ) -> None:
        super().__init__()
        if value_bins != 0 and value_bins < 2:
            raise ValueError(f"value_bins must be 0 or >= 2, got {value_bins}")
        if not (math.isfinite(value_vmin) and math.isfinite(value_vmax) and value_vmin < value_vmax):
            raise ValueError(f"Invalid value range [{value_vmin}, {value_vmax}]")
        if not (math.isfinite(value_sigma) and value_sigma > 0.0):
            raise ValueError(f"value_sigma must be > 0, got {value_sigma}")
        if critic_mode not in ("shared", "top_k_split", "decoupled"):
            raise ValueError(f"Unknown critic_mode: {critic_mode!r}")
        if value_bins > 0 and use_value_norm:
            raise ValueError("HL-Gauss (value_bins > 0) operates in raw return units and refuses use_value_norm=True")

        self.student = student
        d = student.cfg.dim
        self.value_bins = int(value_bins)
        self.value_vmin = float(value_vmin)
        self.value_vmax = float(value_vmax)
        self.value_sigma = float(value_sigma)
        self.critic_mode = str(critic_mode)
        n_layers = len(student.blocks)
        self.critic_unfreeze_top_k = max(0, min(int(critic_unfreeze_top_k), n_layers))
        self.use_value_norm = bool(use_value_norm)
        self._compiled_fn: Any = None

        # Auxiliary heads (all zero-initialized)
        self.pwin_head = nn.Linear(d, 1)
        self.floors_head = nn.Linear(d, 1)
        self.hp_head = nn.Linear(d, 1)
        for h in (self.pwin_head, self.floors_head, self.hp_head):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

        # HL-Gauss 51-bin distributional value head (optional; 0 = scalar student.value heads)
        self.val_dist_combat: nn.Linear | None = None
        self.val_dist_run: nn.Linear | None = None
        if self.value_bins > 0:
            self.val_dist_combat = nn.Linear(d, self.value_bins)
            self.val_dist_run = nn.Linear(d, self.value_bins)
            edges = torch.linspace(self.value_vmin, self.value_vmax, self.value_bins + 1)
            self.register_buffer("val_edges", edges, persistent=False)
            self.register_buffer("val_centers", 0.5 * (edges[:-1] + edges[1:]), persistent=False)
            self._init_hlgauss_zero_mean()
        else:
            self.register_buffer("val_edges", torch.empty(0), persistent=False)
            self.register_buffer("val_centers", torch.empty(0), persistent=False)

        # Optional ValueNorm for scalar-value ablation
        self.value_norm: ValueNorm | None = ValueNorm() if self.use_value_norm else None

        # Critic trunk architecture
        self.critic_top_blocks: nn.ModuleList = nn.ModuleList()
        self.critic_encoder: SpireToE2EStudent | None = None
        if self.critic_mode == "top_k_split" and self.critic_unfreeze_top_k > 0:
            split_at = n_layers - self.critic_unfreeze_top_k
            self.critic_top_blocks = nn.ModuleList(
                copy.deepcopy(student.blocks[i]) for i in range(split_at, n_layers)
            )
        elif self.critic_mode == "decoupled":
            self.critic_encoder = copy.deepcopy(student)
            if hasattr(self.critic_encoder, "_eval_static_cache"):
                self.critic_encoder._eval_static_cache = None
            for unused in ("head_combat", "head_ooc", "act_refs", "act_norm", "kind"):
                mod = getattr(self.critic_encoder, unused, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad_(False)
            # Student's own value module is unused when decoupled critic owns value
            for p in self.student.value.parameters():
                p.requires_grad_(False)

        if zero_init_value_head:
            self.zero_init_value_head()

    @property
    def cfg(self) -> StudentConfig:
        return self.student.cfg

    @property
    def active_value_module(self) -> nn.Module:
        return self.critic_encoder.value if self.critic_encoder is not None else self.student.value

    def _init_hlgauss_zero_mean(self, v0: float = 0.0) -> None:
        """Zero-init HL-Gauss projection weights and center bias at `v0` (default `0.0`) so initial
        predicted value is exact `v0` with zero feature sensitivity (eliminating inherited bias)."""
        if self.val_dist_combat is None or self.val_dist_run is None:
            return
        s_init = _hlgauss_init_sigma(self.value_vmin, self.value_vmax, self.value_sigma)
        c = self.val_centers.detach().to(torch.float64)
        v_c = float(min(max(v0, self.value_vmin), self.value_vmax))
        u = c - v_c
        b_dist = (-0.5 * (u * u) / (s_init * s_init)).to(self.val_dist_combat.bias.dtype)
        with torch.no_grad():
            for head in (self.val_dist_combat, self.val_dist_run):
                nn.init.zeros_(head.weight)
                head.bias.copy_(b_dist.to(head.bias.device))

    def zero_init_value_head(self, v0: float = 0.0) -> None:
        """Zero-initialize value output projections (scalar `v_combat`/`v_run` and HL-Gauss `val_dist_*`)."""
        vmod = self.active_value_module
        with torch.no_grad():
            for head_name in ("v_combat", "v_run"):
                h = getattr(vmod, head_name, None)
                if h is not None:
                    nn.init.zeros_(h.weight)
                    if h.bias is not None:
                        nn.init.zeros_(h.bias)
            if self.val_dist_combat is not None and self.val_dist_run is not None:
                self._init_hlgauss_zero_mean(v0=v0)

    def migrate_scalar_to_hlgauss(self, init_sigma: float | None = None) -> None:
        """Project scalar `v_combat` and `v_run` into HL-Gauss `val_dist_combat` / `val_dist_run`."""
        if self.value_bins <= 0 or self.val_dist_combat is None or self.val_dist_run is None:
            raise ValueError("migrate_scalar_to_hlgauss requires value_bins > 0")
        s = _hlgauss_init_sigma(self.value_vmin, self.value_vmax, self.value_sigma) if init_sigma is None else float(init_sigma)
        vmod = self.active_value_module
        _project_scalar_linear_to_hlgauss(
            vmod.v_combat, self.val_dist_combat, self.val_centers, self.value_vmin, self.value_vmax, s
        )
        _project_scalar_linear_to_hlgauss(
            vmod.v_run, self.val_dist_run, self.val_centers, self.value_vmin, self.value_vmax, s
        )

    def sync_critic_from_student(self, *, zero_init_value_head: bool = False) -> None:
        """Copy loaded student backbone weights into `critic_top_blocks` / `critic_encoder`."""
        n_layers = len(self.student.blocks)
        if self.critic_mode == "top_k_split" and len(self.critic_top_blocks) > 0:
            split_at = n_layers - len(self.critic_top_blocks)
            for idx, blk in enumerate(self.critic_top_blocks):
                blk.load_state_dict(self.student.blocks[split_at + idx].state_dict(), strict=True)
        elif self.critic_mode == "decoupled" and self.critic_encoder is not None:
            self.critic_encoder.load_state_dict(self.student.state_dict(), strict=True)
        if zero_init_value_head:
            self.zero_init_value_head()

    def _critic_backbone_param_ids(self) -> set[int]:
        ids: set[int] = set()
        if self.critic_mode == "top_k_split":
            for p in self.critic_top_blocks.parameters():
                ids.add(id(p))
        elif self.critic_mode == "decoupled" and self.critic_encoder is not None:
            n_layers = len(self.critic_encoder.blocks)
            k = self.critic_unfreeze_top_k
            if k > 0:
                for blk in self.critic_encoder.blocks[n_layers - k :]:
                    for p in blk.parameters():
                        ids.add(id(p))
                if hasattr(self.critic_encoder, "norm") and self.critic_encoder.norm is not None:
                    for p in self.critic_encoder.norm.parameters():
                        ids.add(id(p))
        return ids

    def _critic_head_param_ids(self) -> set[int]:
        ids: set[int] = set()
        vmod = self.active_value_module
        for name, p in vmod.named_parameters():
            # When HL-Gauss is active, legacy scalar linear projections are unused
            if self.value_bins > 0 and (name.startswith("v_combat.") or name.startswith("v_run.")):
                continue
            ids.add(id(p))
        for mod in (self.pwin_head, self.floors_head, self.hp_head, self.val_dist_combat, self.val_dist_run):
            if mod is not None:
                for p in mod.parameters():
                    ids.add(id(p))
        return ids

    def set_freeze_mode(self, mode: str) -> None:
        """Configure trainable parameter masks:
          - 'c0_value_only': freeze policy frontend/trunk/heads; train ONLY critic head + unfrozen top-K critic blocks.
          - 'c1_full_ppo':   train policy + critic head + unfrozen top-K critic blocks (keeping frozen critic layers frozen).
        """
        critic_head_ids = self._critic_head_param_ids()
        critic_bb_ids = self._critic_backbone_param_ids()
        critic_train_ids = critic_head_ids | critic_bb_ids

        if mode == "c0_value_only":
            for p in self.parameters():
                p.requires_grad_(id(p) in critic_train_ids)
        elif mode == "c1_full_ppo":
            # Start by freezing everything, then unfreeze policy student params and trainable critic params
            for p in self.parameters():
                p.requires_grad_(False)
            unused_student_val_ids: set[int] = set()
            if self.critic_mode == "decoupled":
                unused_student_val_ids.update(id(p) for p in self.student.value.parameters())
            elif self.value_bins > 0:
                for name, p in self.student.value.named_parameters():
                    if name.startswith("v_combat.") or name.startswith("v_run."):
                        unused_student_val_ids.add(id(p))
            for p in self.student.parameters():
                if id(p) not in unused_student_val_ids:
                    p.requires_grad_(True)
            for p in self.parameters():
                if id(p) in critic_train_ids:
                    p.requires_grad_(True)
        else:
            raise ValueError(f"Unknown freeze mode: {mode!r}")

    def split_trainable_param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """Return `(policy_params, critic_head_params, critic_backbone_params)` for trainable parameters."""
        critic_head_ids = self._critic_head_param_ids()
        critic_bb_ids = self._critic_backbone_param_ids()
        pol: list[nn.Parameter] = []
        c_head: list[nn.Parameter] = []
        c_bb: list[nn.Parameter] = []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in critic_head_ids:
                c_head.append(p)
            elif pid in critic_bb_ids:
                c_bb.append(p)
            else:
                pol.append(p)
        return pol, c_head, c_bb

    def param_groups_summary(self) -> dict[str, int]:
        pol, c_head, c_bb = self.split_trainable_param_groups()
        tot = sum(p.numel() for p in self.parameters())
        trn = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_ch = sum(p.numel() for p in c_head)
        n_cb = sum(p.numel() for p in c_bb)
        return {
            "total": tot,
            "trainable": trn,
            "policy_trainable": sum(p.numel() for p in pol),
            "value_trainable": n_ch + n_cb,
            "critic_head_trainable": n_ch,
            "critic_backbone_trainable": n_cb,
        }

    def compile_model(self, *, mode: str = "default") -> None:
        """Optionally compile the packed forward body (`torch.compile` switch, default OFF)."""
        self._compiled_fn = torch.compile(self._forward_packed_eager, mode=str(mode), dynamic=True)

    def _heads_from_pooled(
        self, hs: Tensor, is_combat: Tensor, vmod: nn.Module
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor, Tensor]:
        """Compute `(v_combat, v_run, value, pwin_logit, value_logits, floors_pred, hp_pred)` in fp32."""
        pwin_logit = F.linear(hs, self.pwin_head.weight, self.pwin_head.bias).squeeze(-1)
        floors_pred = F.linear(hs, self.floors_head.weight, self.floors_head.bias).squeeze(-1)
        hp_pred = F.linear(hs, self.hp_head.weight, self.hp_head.bias).squeeze(-1)
        if self.value_bins > 0 and self.val_dist_combat is not None and self.val_dist_run is not None:
            vc_logits = F.linear(hs, self.val_dist_combat.weight, self.val_dist_combat.bias).float()
            vr_logits = F.linear(hs, self.val_dist_run.weight, self.val_dist_run.bias).float()
            centers = self.val_centers.to(device=hs.device, dtype=torch.float32)
            v_combat = (F.softmax(vc_logits, dim=-1) * centers).sum(dim=-1)
            v_run = (F.softmax(vr_logits, dim=-1) * centers).sum(dim=-1)
            value_logits = torch.where(is_combat[:, None], vc_logits, vr_logits)
            value = torch.where(is_combat, v_combat, v_run)
        else:
            v_combat = F.linear(hs, vmod.v_combat.weight, vmod.v_combat.bias).squeeze(-1)
            v_run = F.linear(hs, vmod.v_run.weight, vmod.v_run.bias).squeeze(-1)
            value_logits = None
            value = torch.where(is_combat, v_combat, v_run)
        return v_combat, v_run, value, pwin_logit, value_logits, floors_pred, hp_pred

    def _run_value_packed(
        self,
        x_pack: Tensor,
        cu: Tensor,
        global_packed_idx: Tensor,
        max_seqlen: int,
        is_combat: Tensor,
        *,
        varlen_mode: str = "auto",
        value_grad_scale: float = 1.0,
        detach_trunk: bool = False,
        vmod: nn.Module | None = None,
        extra_blocks: nn.ModuleList | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor, Tensor]:
        """Run optional `extra_blocks` + `ValueModule` + RL heads on packed trunk residual `x_pack`."""
        B = int(global_packed_idx.shape[0])
        nz = int(x_pack.shape[0])
        if detach_trunk or self.student.cfg.valve or value_grad_scale == 0.0:
            z = x_pack.detach()
        else:
            z = scale_grad(x_pack, value_grad_scale)

        vmod = self.active_value_module if vmod is None else vmod
        full = Varlen(cu, cu, max_seqlen, max_seqlen, nz, nz, mode=varlen_mode)
        if extra_blocks is not None:
            for blk in extra_blocks:
                z = blk.forward_packed(z, full)
        for blk in vmod.blocks[:-1]:
            z = blk.forward_packed(z, full)
        if len(vmod.blocks):
            one = torch.arange(B + 1, dtype=torch.int32, device=z.device)
            z0 = vmod.blocks[-1].forward_query(
                z, global_packed_idx, Varlen(one, cu, 1, max_seqlen, B, nz, mode=varlen_mode)
            )
        else:
            z0 = z[global_packed_idx]

        with torch.autocast(z0.device.type, enabled=False):
            hs = vmod.norm(z0.float())
            return self._heads_from_pooled(hs, is_combat, vmod)

    def _forward_packed_eager(
        self,
        batch: Batch,
        *,
        meta: PackedMeta | None = None,
        bf16: bool | None = None,
        apply_cycle_ban: bool = True,
        varlen_mode: str = "auto",
        split_heads_by_combat: bool = True,
        compute_policy: bool = True,
        compute_value: bool = True,
        value_grad_scale: float = 1.0,
        detach_trunk_for_value: bool = False,
    ) -> StudentRLOut:
        """Packed Varlen forward returning `StudentRLOut`."""
        student = self.student
        dev = batch["tok_mask"].device
        act_mask_orig = batch["act_mask"]
        act_mask = apply_cycle_ban_mask(act_mask_orig, batch.get("history")) if apply_cycle_ban else act_mask_orig
        B, T = batch["tok_mask"].shape
        A = act_mask.shape[1]
        BT = B * T
        d = student.cfg.dim
        n_layers = len(student.blocks)
        k_split = len(self.critic_top_blocks) if self.critic_mode == "top_k_split" else 0
        split_at = n_layers - k_split

        with student._autocast(dev, bf16):
            need_student_trunk = compute_policy or (compute_value and self.critic_mode != "decoupled")
            is_combat: Tensor | None = None
            x_split: Tensor | None = None
            x_full: Tensor | None = None
            cu = global_packed_idx = tok_to_packed = act_valid_flat = act_row = None
            max_seqlen = 0
            enc: dict[str, Any] = {}

            if need_student_trunk:
                # In C0 (`compute_policy=False`) with `top_k_split` or detached shared trunk,
                # skip saving activations in the frozen bottom trunk for major speed & memory savings.
                no_grad_bottom = (not compute_policy) and (
                    self.critic_mode == "top_k_split" or detach_trunk_for_value or student.cfg.valve or value_grad_scale == 0.0
                )
                with torch.set_grad_enabled(torch.is_grad_enabled() and not no_grad_bottom):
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
                        x_pack, cu, tok_to_packed, global_packed_idx, act_valid_flat, act_row, max_seqlen = (
                            _build_packed_from_enc(enc, batch["tok_mask"], act_mask_orig)
                        )
                    n_tok_pack = int(x_pack.shape[0])
                    attn = Varlen(cu, cu, max_seqlen, max_seqlen, n_tok_pack, n_tok_pack, mode=varlen_mode)
                    x = x_pack
                    for blk in student.blocks[:split_at]:
                        x = blk.forward_packed(x, attn)
                    x_split = x
                    is_combat = enc["is_combat"]

                if compute_policy or self.critic_mode == "shared":
                    for blk in student.blocks[split_at:]:
                        x = blk.forward_packed(x, attn)
                    x_full = x

            if compute_policy:
                assert x_full is not None and global_packed_idx is not None and tok_to_packed is not None
                assert act_valid_flat is not None and act_row is not None and is_combat is not None
                h_pack = student.norm(x_full)
                post_global: Tensor | None = enc["post_global"]
                if post_global is not None:
                    h_pack = h_pack.index_add(0, global_packed_idx, post_global.to(h_pack.dtype))

                R: Tensor = enc["R"]
                a0: int = enc["a0"]
                N: int = enc["N"]
                P_act: Tensor = enc["P_act"]

                ra_valid = R[a0:N][act_valid_flat]
                ra_flat = ra_valid.reshape(-1)
                valid_ref = ra_flat < BT
                safe_base = torch.where(valid_ref, ra_flat, torch.zeros_like(ra_flat))
                packed_ref_idx = tok_to_packed[safe_base]

                refs_valid = _take(h_pack, packed_ref_idx, valid_ref).view(act_valid_flat.shape[0], 3 * d)
                h_opt_valid = student.act_norm(P_act[act_valid_flat].to(h_pack.dtype) + student.act_refs(refs_valid))
                h_state = h_pack[global_packed_idx]
                e_kind_valid = student.kind(enc["act_kind"].reshape(-1)[act_valid_flat])

                def _score_heads(h_o: Tensor, h_s: Tensor, e_k: Tensor) -> Tensor:
                    if not split_heads_by_combat:
                        zc = student.head_combat.forward_packed(h_o, h_s, e_k, act_row)
                        zo = student.head_ooc.forward_packed(h_o, h_s, e_k, act_row)
                        return torch.where(is_combat[act_row], zc, zo)
                    z_out = torch.empty(act_row.shape[0], dtype=torch.float32, device=dev)
                    if meta is not None and (meta.cmb_act_pos.numel() + meta.ooc_act_pos.numel()) == act_row.shape[0]:
                        cmb_idx, ooc_idx = meta.cmb_act_pos, meta.ooc_act_pos
                    else:
                        act_is_cmb = is_combat[act_row]
                        cmb_idx = torch.nonzero(act_is_cmb, as_tuple=False).squeeze(-1)
                        ooc_idx = torch.nonzero(~act_is_cmb, as_tuple=False).squeeze(-1)
                    if cmb_idx.numel() > 0:
                        z_out = z_out.index_copy(
                            0,
                            cmb_idx,
                            student.head_combat.forward_packed(
                                h_o[cmb_idx], h_s, e_k[cmb_idx], act_row[cmb_idx]
                            ).float(),
                        )
                    if ooc_idx.numel() > 0:
                        z_out = z_out.index_copy(
                            0,
                            ooc_idx,
                            student.head_ooc.forward_packed(
                                h_o[ooc_idx], h_s, e_k[ooc_idx], act_row[ooc_idx]
                            ).float(),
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
            else:
                logits = torch.full((B, A), float("-inf"), dtype=torch.float32, device=dev)

            if compute_value:
                if self.critic_mode == "decoupled" and self.critic_encoder is not None:
                    c_enc_mod = self.critic_encoder
                    n_c = len(c_enc_mod.blocks)
                    k_c = self.critic_unfreeze_top_k
                    frozen_end = n_c - k_c
                    with torch.no_grad():
                        if meta is not None:
                            c_enc = encode_frontend_packed(c_enc_mod, batch, meta)
                            cx_pack = c_enc["x_pack"]
                            c_cu = meta.cu_seqlens
                            c_max = meta.max_seqlen
                            c_gidx = meta.global_packed_idx
                        else:
                            c_enc = c_enc_mod.encode_trunk_input(batch)
                            cx_pack, c_cu, _, c_gidx, _, _, c_max = _build_packed_from_enc(
                                c_enc, batch["tok_mask"], act_mask_orig
                            )
                        c_attn = Varlen(c_cu, c_cu, c_max, c_max, int(cx_pack.shape[0]), int(cx_pack.shape[0]), mode=varlen_mode)
                        cx = cx_pack
                        for blk in c_enc_mod.blocks[:frozen_end]:
                            cx = blk.forward_packed(cx, c_attn)
                        if is_combat is None:
                            is_combat = c_enc["is_combat"]
                    cx = cx.detach()
                    for blk in c_enc_mod.blocks[frozen_end:]:
                        cx = blk.forward_packed(cx, c_attn)
                    v_combat, v_run, value, pwin_logit, value_logits, floors_pred, hp_pred = self._run_value_packed(
                        cx,
                        c_cu,
                        c_gidx,
                        c_max,
                        is_combat,
                        varlen_mode=varlen_mode,
                        value_grad_scale=1.0,
                        detach_trunk=False,
                        vmod=c_enc_mod.value,
                    )
                elif self.critic_mode == "top_k_split" and k_split > 0:
                    assert x_split is not None and cu is not None and global_packed_idx is not None and is_combat is not None
                    v_combat, v_run, value, pwin_logit, value_logits, floors_pred, hp_pred = self._run_value_packed(
                        x_split,
                        cu,
                        global_packed_idx,
                        max_seqlen,
                        is_combat,
                        varlen_mode=varlen_mode,
                        value_grad_scale=0.0,  # strict detach into critic_top_blocks -> zero policy trunk bleed
                        detach_trunk=True,
                        vmod=student.value,
                        extra_blocks=self.critic_top_blocks,
                    )
                else:
                    assert x_full is not None and cu is not None and global_packed_idx is not None and is_combat is not None
                    v_combat, v_run, value, pwin_logit, value_logits, floors_pred, hp_pred = self._run_value_packed(
                        x_full,
                        cu,
                        global_packed_idx,
                        max_seqlen,
                        is_combat,
                        varlen_mode=varlen_mode,
                        value_grad_scale=value_grad_scale,
                        detach_trunk=detach_trunk_for_value,
                        vmod=student.value,
                    )
            else:
                zeros = torch.zeros(B, dtype=torch.float32, device=dev)
                v_combat = v_run = value = pwin_logit = floors_pred = hp_pred = zeros
                value_logits = None

        assert is_combat is not None
        logp = torch.log_softmax(logits.float(), dim=-1) if compute_policy else logits
        return StudentRLOut(
            logits=logits,
            logp=logp,
            v_combat=v_combat,
            v_run=v_run,
            value=value,
            pwin_logit=pwin_logit,
            is_combat=is_combat,
            value_logits=value_logits,
            floors_pred=floors_pred,
            hp_pred=hp_pred,
        )

    def forward_packed(
        self,
        batch: Batch,
        *,
        meta: PackedMeta | None = None,
        bf16: bool | None = None,
        apply_cycle_ban: bool = True,
        varlen_mode: str = "auto",
        split_heads_by_combat: bool = True,
        compute_policy: bool = True,
        compute_value: bool = True,
        value_grad_scale: float = 1.0,
        detach_trunk_for_value: bool = False,
    ) -> StudentRLOut:
        fn = self._compiled_fn if self._compiled_fn is not None else self._forward_packed_eager
        return fn(
            batch,
            meta=meta,
            bf16=bf16,
            apply_cycle_ban=apply_cycle_ban,
            varlen_mode=varlen_mode,
            split_heads_by_combat=split_heads_by_combat,
            compute_policy=compute_policy,
            compute_value=compute_value,
            value_grad_scale=value_grad_scale,
            detach_trunk_for_value=detach_trunk_for_value,
        )

    def forward_dense(
        self,
        batch: Batch,
        *,
        bf16: bool | None = None,
        apply_cycle_ban: bool = True,
        value_grad_scale: float = 1.0,
        detach_trunk_for_value: bool = False,
    ) -> StudentRLOut:
        """Dense padded fallback matching `forward_packed` across all critic modes and HL-Gauss."""
        student = self.student
        dev = batch["tok_mask"].device
        act_mask = apply_cycle_ban_mask(batch["act_mask"], batch.get("history")) if apply_cycle_ban else batch["act_mask"]
        n_layers = len(student.blocks)
        k_split = len(self.critic_top_blocks) if self.critic_mode == "top_k_split" else 0
        split_at = n_layers - k_split

        with student._autocast(dev, bf16):
            enc = student.encode_trunk_input(batch)
            x_tr: Tensor = enc["x_tr"]
            tr_mask: Tensor = enc["tr_mask"]
            B, _T_tr, d = x_tr.shape
            T: int = enc["T"]
            A = act_mask.shape[1]
            BT = B * T
            keep = tr_mask[:, None, None, :]

            x = x_tr
            for blk in student.blocks[:split_at]:
                x = blk(x, keep)
            x_split = x
            for blk in student.blocks[split_at:]:
                x = blk(x, keep)
            h_tr = student.norm(x)

            post_global: Tensor | None = enc["post_global"]
            h_tok_out = h_tr[:, :T]
            if post_global is not None:
                g_idx = torch.arange(B, device=h_tr.device) * T
                h_tok_out = h_tok_out.reshape(BT, d).index_add(0, g_idx, post_global.to(h_tr.dtype)).view(B, T, d)

            R: Tensor = enc["R"]
            a0: int = enc["a0"]
            N: int = enc["N"]
            P_act: Tensor = enc["P_act"]
            ra = R[a0:N].reshape(-1)
            refs = _take(h_tok_out.reshape(BT, d), ra, ra < BT).view(B * A, 3 * d)
            h_opt = student.act_norm(P_act.to(h_tok_out.dtype) + student.act_refs(refs)).view(B, A, d)
            h_state = h_tok_out[:, 0]
            act_kind: Tensor = enc["act_kind"]
            h_opt, act_kind, act_mask = student.extend_actions(enc, h_tok_out, h_state, h_opt, act_kind, act_mask)
            e_kind = student.kind(act_kind)

            if student.cfg.fp32_heads:
                with torch.autocast(h_opt.device.type, enabled=False):
                    zc = student.head_combat(h_opt.float(), h_state.float(), e_kind.float())
                    zo = student.head_ooc(h_opt.float(), h_state.float(), e_kind.float())
            else:
                zc = student.head_combat(h_opt, h_state, e_kind)
                zo = student.head_ooc(h_opt, h_state, e_kind)

            is_combat: Tensor = enc["is_combat"]
            logits = torch.where(is_combat[:, None], zc, zo).float().masked_fill(~act_mask, float("-inf"))

            if self.critic_mode == "decoupled" and self.critic_encoder is not None:
                c_enc_mod = self.critic_encoder
                c_enc = c_enc_mod.encode_trunk_input(batch)
                z = c_enc["x_tr"]
                c_keep = c_enc["tr_mask"][:, None, None, :]
                n_c = len(c_enc_mod.blocks)
                frozen_end = n_c - self.critic_unfreeze_top_k
                with torch.no_grad():
                    for blk in c_enc_mod.blocks[:frozen_end]:
                        z = blk(z, c_keep)
                z = z.detach()
                for blk in c_enc_mod.blocks[frozen_end:]:
                    z = blk(z, c_keep)
                vmod = c_enc_mod.value
                v_keep = c_keep
            elif self.critic_mode == "top_k_split" and k_split > 0:
                z = x_split.detach()
                for blk in self.critic_top_blocks:
                    z = blk(z, keep)
                vmod = student.value
                v_keep = keep
            else:
                if detach_trunk_for_value or student.cfg.valve or value_grad_scale == 0.0:
                    z = x.detach()
                else:
                    z = scale_grad(x, value_grad_scale)
                vmod = student.value
                v_keep = keep

            for blk in vmod.blocks[:-1]:
                z = blk(z, v_keep)
            z0 = vmod.blocks[-1].forward_first(z, v_keep) if len(vmod.blocks) else z[:, 0]
            with torch.autocast(z0.device.type, enabled=False):
                hs = vmod.norm(z0.float())
                v_combat, v_run, value, pwin_logit, value_logits, floors_pred, hp_pred = self._heads_from_pooled(
                    hs, is_combat, vmod
                )

        logp = torch.log_softmax(logits.float(), dim=-1)
        return StudentRLOut(
            logits=logits,
            logp=logp,
            v_combat=v_combat,
            v_run=v_run,
            value=value,
            pwin_logit=pwin_logit,
            is_combat=is_combat,
            value_logits=value_logits,
            floors_pred=floors_pred,
            hp_pred=hp_pred,
        )

    def forward(
        self,
        batch: Batch,
        *,
        meta: PackedMeta | None = None,
        use_packed: bool = True,
        bf16: bool | None = None,
        apply_cycle_ban: bool = True,
        value_grad_scale: float = 1.0,
        detach_trunk_for_value: bool = False,
        compute_policy: bool = True,
        compute_value: bool = True,
    ) -> StudentRLOut:
        if use_packed:
            return self.forward_packed(
                batch,
                meta=meta,
                bf16=bf16,
                apply_cycle_ban=apply_cycle_ban,
                compute_policy=compute_policy,
                compute_value=compute_value,
                value_grad_scale=value_grad_scale,
                detach_trunk_for_value=detach_trunk_for_value,
            )
        return self.forward_dense(
            batch,
            bf16=bf16,
            apply_cycle_ban=apply_cycle_ban,
            value_grad_scale=value_grad_scale,
            detach_trunk_for_value=detach_trunk_for_value,
        )

    def rl_heads_state_dict(self) -> dict[str, Any]:
        """Serialize all RL-specific heads/modules outside `student` for clean checkpointing & resume."""
        out: dict[str, Any] = {
            "value_bins": int(self.value_bins),
            "value_vmin": float(self.value_vmin),
            "value_vmax": float(self.value_vmax),
            "value_sigma": float(self.value_sigma),
            "critic_mode": str(self.critic_mode),
            "critic_unfreeze_top_k": int(self.critic_unfreeze_top_k),
            "use_value_norm": bool(self.use_value_norm),
            "pwin_head": {k: v.detach().cpu().clone() for k, v in self.pwin_head.state_dict().items()},
            "floors_head": {k: v.detach().cpu().clone() for k, v in self.floors_head.state_dict().items()},
            "hp_head": {k: v.detach().cpu().clone() for k, v in self.hp_head.state_dict().items()},
        }
        if self.val_dist_combat is not None and self.val_dist_run is not None:
            out["val_dist_combat"] = {k: v.detach().cpu().clone() for k, v in self.val_dist_combat.state_dict().items()}
            out["val_dist_run"] = {k: v.detach().cpu().clone() for k, v in self.val_dist_run.state_dict().items()}
        if len(self.critic_top_blocks) > 0:
            out["critic_top_blocks"] = {
                k.removeprefix("_orig_mod."): v.detach().cpu().clone()
                for k, v in self.critic_top_blocks.state_dict().items()
            }
        if self.critic_encoder is not None:
            out["critic_encoder"] = {
                k.removeprefix("_orig_mod."): v.detach().cpu().clone()
                for k, v in self.critic_encoder.state_dict().items()
            }
        if self.value_norm is not None:
            out["value_norm"] = {k: v.detach().cpu().clone() for k, v in self.value_norm.state_dict().items()}
        return out

    def load_rl_heads_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore RL heads/modules saved by `rl_heads_state_dict()`."""
        for attr in ("pwin_head", "floors_head", "hp_head"):
            if attr in state and state[attr] is not None:
                getattr(self, attr).load_state_dict({k: v.float() for k, v in state[attr].items()}, strict=True)
        if self.val_dist_combat is not None and "val_dist_combat" in state and state["val_dist_combat"] is not None:
            self.val_dist_combat.load_state_dict({k: v.float() for k, v in state["val_dist_combat"].items()}, strict=True)
        if self.val_dist_run is not None and "val_dist_run" in state and state["val_dist_run"] is not None:
            self.val_dist_run.load_state_dict({k: v.float() for k, v in state["val_dist_run"].items()}, strict=True)
        if len(self.critic_top_blocks) > 0 and "critic_top_blocks" in state and state["critic_top_blocks"] is not None:
            self.critic_top_blocks.load_state_dict(
                {k.removeprefix("_orig_mod."): v.float() for k, v in state["critic_top_blocks"].items()}, strict=True
            )
        if self.critic_encoder is not None and "critic_encoder" in state and state["critic_encoder"] is not None:
            self.critic_encoder.load_state_dict(
                {k.removeprefix("_orig_mod."): v.float() for k, v in state["critic_encoder"].items()}, strict=True
            )
        if self.value_norm is not None and "value_norm" in state and state["value_norm"] is not None:
            self.value_norm.load_state_dict(dict(state["value_norm"]), strict=True)


def load_rl_student_from_ckpt(
    wrapper: StudentRLWrapper,
    ckpt_path: Path | str,
    *,
    zero_init_value_head: bool = False,
    hlgauss_migrate_from_scalar: bool = False,
) -> dict[str, Any]:
    """Load `SpireToE2EStudent` weights (and optional RL heads) from an EMA checkpoint."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v.float() for k, v in ck["state_dict"].items()}
    wrapper.student.load_state_dict(sd, strict=True)
    # Sync cloned critic trunk layers from loaded student before optionally restoring RL heads
    wrapper.sync_critic_from_student(zero_init_value_head=False)
    has_rl_heads = isinstance(ck.get("rl_heads_state_dict"), Mapping)
    if has_rl_heads:
        wrapper.load_rl_heads_state_dict(ck["rl_heads_state_dict"])
    elif "pwin_head_state_dict" in ck and ck["pwin_head_state_dict"] is not None:
        psd = {k: v.float() for k, v in ck["pwin_head_state_dict"].items()}
        wrapper.pwin_head.load_state_dict(psd, strict=True)

    # Fresh init policies when starting from a distilled checkpoint without saved HL-Gauss/RL heads
    if not has_rl_heads:
        if hlgauss_migrate_from_scalar and wrapper.value_bins > 0:
            wrapper.migrate_scalar_to_hlgauss()
        elif zero_init_value_head:
            wrapper.zero_init_value_head()
    elif zero_init_value_head:
        wrapper.zero_init_value_head()
    return ck


def save_rl_ema_ckpt(
    out_path: Path,
    ema_wrapper: StudentRLWrapper,
    tok: Tokenizer,
    meta: dict[str, Any],
    *,
    bf16_weights: bool = True,
) -> None:
    """Save EMA checkpoint 100% compatible with `eval_spire_e2e_mopd.py` (`strict=True` on `state_dict`),
    plus `pwin_head_state_dict` and `rl_heads_state_dict` as separate top-level fields for Stage C/D reuse.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd: dict[str, Tensor] = {}
    for k, v in ema_wrapper.student.state_dict().items():
        kc = k.removeprefix("_orig_mod.")
        if bf16_weights and v.is_floating_point() and v.numel() >= 16384:
            sd[kc] = v.detach().cpu().to(torch.bfloat16)
        else:
            sd[kc] = v.detach().cpu().clone()
    pwin_sd = {k: v.detach().cpu().clone() for k, v in ema_wrapper.pwin_head.state_dict().items()}
    payload = {
        "format": STUDENT_FORMAT,
        "student_config": ema_wrapper.student.cfg.to_dict(),
        "tokenizer_config": dataclasses.asdict(tok.config),
        "vocab_hash": tok.vocab.hash,
        "vocab_registry": export_vocab_registry(tok.vocab),
        "state_dict": sd,
        "pwin_head_state_dict": pwin_sd,
        "rl_heads_state_dict": ema_wrapper.rl_heads_state_dict(),
        "meta": meta,
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, out_path)


class TeacherWithValueRunner(SharedPoolFixedBucketTeacherRunner):
    """Subclass of `SharedPoolFixedBucketTeacherRunner` exposing teacher `(logits, value, pwin_logit)`
    in a single CUDA Graph replay (or single eager forward) with ZERO extra compute.
    """

    def _precapture_all(self, shapes: Sequence[BatchShape]) -> None:
        assert self.shared_pool is not None
        assert not self.net.training, "TeacherWithValueRunner requires net.eval()"
        side = torch.cuda.Stream(self.device)
        for shape in shapes:
            layout, nbytes = packed_layout(
                shape,
                self.tok.width,
                draw_k=0,
                random_ban_input=self.random_ban_input,
            )
            ring: list[list[Any]] = []
            for _ in range(2):
                hb = torch.zeros(nbytes, dtype=torch.uint8, pin_memory=True)
                views = packed_views(hb, layout)
                arrs = {k: v.numpy() for k, v in views.items()}
                ring.append([hb, arrs, None])
            dev_buf = torch.zeros(nbytes, dtype=torch.uint8, device=self.device)
            inputs = packed_views(dev_buf, layout)
            if "tok_mask" in inputs:
                inputs["tok_mask"][:, 0] = True
            if "act_mask" in inputs:
                inputs["act_mask"][:, 0] = True

            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side), torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
                for _ in range(2):
                    self.net(inputs)
            torch.cuda.current_stream(self.device).wait_stream(side)

            g = torch.cuda.CUDAGraph()
            with (
                CAPTURE_LOCK,
                torch.inference_mode(),
                torch.cuda.graph(g, pool=self.shared_pool.handle, capture_error_mode="thread_local"),
                torch.autocast("cuda", dtype=self.dtype, cache_enabled=False),
            ):
                outputs = self.net(inputs)
                lv = torch.cat(
                    [
                        outputs["logits"].float(),
                        outputs["value"].float()[:, None],
                        outputs["pwin_logit"].float()[:, None],
                    ],
                    dim=1,
                )
            self.buckets.append(_CapturedBucket(shape=shape, graph=g, dev_buf=dev_buf, lv_out=lv, ring=ring))
        torch.cuda.synchronize(self.device)

    def _run_subbatch_graph_lv(self, sub: list[Sample], bkt: _CapturedBucket) -> tuple[Tensor, Tensor, Tensor]:
        n = len(sub)
        slot_i = bkt.cursor
        bkt.cursor = (slot_i + 1) & 1
        slot = bkt.ring[slot_i]
        host_buf, arrs, prev_ev = slot
        if prev_ev is not None:
            prev_ev.synchronize()

        blk = SampleBlock.from_samples(sub)
        self.tok.collate_block_into(blk, np.arange(n, dtype=np.int64), bkt.shape, arrs)
        bkt.dev_buf.copy_(host_buf, non_blocking=True)
        bkt.graph.replay()
        ev = torch.cuda.Event()
        ev.record()
        slot[2] = ev
        a = bkt.shape.actions
        lv = bkt.lv_out[:n]
        return lv[:, :a].clone(), lv[:, a].clone(), lv[:, a + 1].clone()

    def _run_subbatch_eager_lv(self, sub: list[Sample], chunk_bs: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
        eff_chunk = self.eager_chunk_bs if chunk_bs is None else int(chunk_bs)
        if len(sub) <= eff_chunk:
            use_pin = bool(self.async_h2d and self.cuda)
            batch = self.tok.collate(sub, pin_memory=use_pin)
            if self.cuda:
                batch = {k: (v.to(self.device, non_blocking=use_pin) if torch.is_tensor(v) else v) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
                    out = self.net(batch)
            else:
                out = self.net(batch)
            return out["logits"].float(), out["value"].float(), out["pwin_logit"].float()
        parts_z: list[Tensor] = []
        parts_v: list[Tensor] = []
        parts_p: list[Tensor] = []
        a_max = 0
        for i in range(0, len(sub), eff_chunk):
            z, v, pw = self._run_subbatch_eager_lv(sub[i : i + eff_chunk], chunk_bs=eff_chunk)
            a_max = max(a_max, int(z.shape[1]))
            parts_z.append(z)
            parts_v.append(v)
            parts_p.append(pw)
        n = len(sub)
        dev = parts_z[0].device
        out_z = torch.full((n, a_max), float("-inf"), dtype=torch.float32, device=dev)
        pos = 0
        for z in parts_z:
            nz = int(z.shape[0])
            out_z[pos : pos + nz, : int(z.shape[1])] = z
            pos += nz
        return out_z, torch.cat(parts_v, dim=0), torch.cat(parts_p, dim=0)

    def _run_subbatch_lv(self, sub: list[Sample]) -> tuple[Tensor, Tensor, Tensor]:
        self.sub_batches += 1
        if self.buckets:
            need = self.tok.shape_of(sub)
            bkt = self._find_bucket(need)
            if bkt is not None:
                self.graph_hits += 1
                return self._run_subbatch_graph_lv(sub, bkt)
        self.eager_fallbacks += 1
        return self._run_subbatch_eager_lv(sub)

    @torch.inference_mode()
    def infer_with_value(self, samples: list[Sample]) -> tuple[Tensor, Tensor, Tensor]:
        """Run teacher forward returning `(logits [N, A], value [N], pwin_logit [N])` in fp32."""
        self.calls += 1
        n = len(samples)
        if n == 0:
            empty_z = torch.empty((0, 0), dtype=torch.float32, device=self.device)
            empty_v = torch.empty((0,), dtype=torch.float32, device=self.device)
            return empty_z, empty_v, empty_v
        if not self.buckets:
            if self.split_tok <= 0 or n < 96:
                return self._run_subbatch_lv(samples)
        elif self.split_tok <= 0 or n < 2 * self.min_split_size:
            return self._run_subbatch_lv(samples)

        short_idx: list[int] = []
        long_idx: list[int] = []
        for i, s in enumerate(samples):
            if s.counts[0] <= self.split_tok:
                short_idx.append(i)
            else:
                long_idx.append(i)
        if len(short_idx) < self.min_split_size or len(long_idx) < self.min_split_size:
            return self._run_subbatch_lv(samples)

        z_s, v_s, p_s = self._run_subbatch_lv([samples[i] for i in short_idx])
        z_l, v_l, p_l = self._run_subbatch_lv([samples[i] for i in long_idx])
        a_max = max(int(z_s.shape[1]), int(z_l.shape[1]))
        dev = z_s.device
        out_z = torch.full((n, a_max), float("-inf"), dtype=torch.float32, device=dev)
        out_v = torch.empty((n,), dtype=torch.float32, device=dev)
        out_p = torch.empty((n,), dtype=torch.float32, device=dev)
        idx_s = self._h2d_index_async(short_idx, dev)
        idx_l = self._h2d_index_async(long_idx, dev)
        out_z[idx_s, : z_s.shape[1]] = z_s
        out_z[idx_l, : z_l.shape[1]] = z_l
        out_v[idx_s] = v_s
        out_v[idx_l] = v_l
        out_p[idx_s] = p_s
        out_p[idx_l] = p_l
        return out_z, out_v, out_p


__all__ = [
    "StudentRLOut",
    "StudentRLWrapper",
    "TeacherWithValueRunner",
    "load_rl_student_from_ckpt",
    "save_rl_ema_ckpt",
]
