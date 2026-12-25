"""Core PyTorch Transformer backbone primitives for `spire_coop`.

Provides `NetConfig`, `flash_attn_ok`, `Varlen`, `Block`, `PolicyHead`, and
`ValueModule` with identical parameter names and checkpoint layout so existing
student checkpoints load with `strict=True` and zero external dependency on
`ppo.e2e`.

Adapted from `spire-mentor` (`sts2-pycli/python/ppo/e2e/net.py`, MIT License,
Copyright (c) 2025-2026 Thomas Friedel). See `NOTICE` for full license text.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class NetConfig:
    """Backbone dimensions shared by `Block`, `PolicyHead`, and `ValueModule`."""

    dim: int = 256
    n_layers: int = 6
    n_heads: int = 4
    ffn: int = 704
    num_hidden: int = 512
    head_hidden: int = 256
    value_layers: int = 1
    emb_std: float = 0.4
    valve: bool = False
    fp32_heads: bool = False

    def __post_init__(self) -> None:
        if self.dim % self.n_heads:
            raise ValueError(f"dim {self.dim} is not a multiple of n_heads {self.n_heads}")

    def to_dict(self) -> dict[str, Any]:
        """Plain types only, so `torch.load(weights_only=True)` reads it back."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NetConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown NetConfig fields {unknown}")
        return cls(**dict(d))


@cache
def _cuda_capability(index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(index)


def flash_attn_ok(device: torch.device) -> bool:
    """Whether `varlen_attn` (FlashAttention) can run on `device` (CUDA Ampere+ / SM 8.0+)."""
    if device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _cuda_capability(index) >= (8, 0)


class Varlen:
    """Attention over variable-length rows packed back to back (`cu_q`, `cu_k`).

    - ``mode="varlen"`` calls ``torch.nn.attention.varlen.varlen_attn`` (CUDA SM 8.0+, bf16/fp16).
    - ``mode="pad"`` scatters q, k, v into a padded batch for SDPA and gathers outputs back
      (works on any device and dtype, including CPU/fp32).
    - ``mode="auto"`` picks ``"varlen"`` whenever ``flash_attn_ok(q.device)`` and bf16/fp16.
    """

    def __init__(
        self,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        max_q: int,
        max_k: int,
        n_q: int,
        n_k: int,
        mode: str = "auto",
    ) -> None:
        if mode not in ("auto", "varlen", "pad"):
            raise ValueError(f"attention mode {mode!r}")
        self.cu_q, self.cu_k, self.max_q, self.max_k = cu_q, cu_k, int(max_q), int(max_k)
        self.n_q, self.n_k, self.mode = int(n_q), int(n_k), mode
        self._rc: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._keep: torch.Tensor | None = None

    def _row_col(self, which: str) -> tuple[torch.Tensor, torch.Tensor]:
        if which == "k" and self.cu_k is self.cu_q and self.n_k == self.n_q:
            which = "q"
        if which not in self._rc:
            cu, n = (self.cu_q, self.n_q) if which == "q" else (self.cu_k, self.n_k)
            cu = cu.long()
            b = cu.shape[0] - 1
            row = torch.repeat_interleave(
                torch.arange(b, device=cu.device), cu.diff(), output_size=n
            )
            self._rc[which] = (row, torch.arange(n, device=cu.device) - cu[row])
        return self._rc[which]

    def _keep_mask(self, device: torch.device) -> torch.Tensor:
        if self._keep is None or self._keep.device != device:
            n_k = self.cu_k.long().diff()
            keep = torch.arange(self.max_k, device=device)[None, :] < n_k[:, None]
            self._keep = keep[:, None, None, :]
        return self._keep

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """`q` `[n_q, H, d]`, `k` and `v` `[n_k, H, d]` -> `[n_q, H, d]`."""
        mode = self.mode
        if mode == "auto":
            ok = q.dtype in (torch.bfloat16, torch.float16) and flash_attn_ok(q.device)
            mode = "varlen" if ok else "pad"
        if mode == "varlen":
            from torch.nn.attention.varlen import varlen_attn

            return varlen_attn(q, k, v, self.cu_q, self.cu_k, self.max_q, self.max_k)
        b = self.cu_q.shape[0] - 1
        if b == 1 and self.n_q == self.max_q and self.n_k == self.max_k:
            ap = F.scaled_dot_product_attention(
                q.unsqueeze(0).transpose(1, 2),
                k.unsqueeze(0).transpose(1, 2),
                v.unsqueeze(0).transpose(1, 2),
            )
            return ap.transpose(1, 2).squeeze(0)
        rq, cq = self._row_col("q")
        rk, ck = self._row_col("k")
        qp = q.new_zeros((b, self.max_q, *q.shape[1:]))
        kp = k.new_zeros((b, self.max_k, *k.shape[1:]))
        vp = v.new_zeros((b, self.max_k, *v.shape[1:]))
        qp[rq, cq], kp[rk, ck], vp[rk, ck] = q, k, v
        ap = F.scaled_dot_product_attention(
            qp.transpose(1, 2),
            kp.transpose(1, 2),
            vp.transpose(1, 2),
            attn_mask=self._keep_mask(q.device),
        )
        return ap.transpose(1, 2)[rq, cq]


class Block(nn.Module):
    """Pre-norm Transformer block: RMSNorm, multi-head SDPA, RMSNorm, SwiGLU; no biases."""

    def __init__(self, dim: int, heads: int, ffn: int) -> None:
        super().__init__()
        self.heads = heads
        self.n1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.n2 = nn.RMSNorm(dim)
        self.w1 = nn.Linear(dim, ffn, bias=False)
        self.v = nn.Linear(dim, ffn, bias=False)
        self.w2 = nn.Linear(ffn, dim, bias=False)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """`x` `[B, T, D]`; `keep` `[B, 1, 1, T]` True = key to attend to."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).unbind(2)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=keep
        )
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.v(h))

    def forward_packed(self, x: torch.Tensor, attn: Varlen) -> torch.Tensor:
        """`forward` on packed tokens `x` `[N, D]` (rows given by `attn`)."""
        n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, 3, self.heads, d // self.heads).unbind(1)
        x = x + self.out(attn(q, k, v).reshape(n, d))
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.v(h))

    def forward_first(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """`forward`'s output at token 0 only, `[B, D]`."""
        b, t, d = x.shape
        hd = d // self.heads
        h = self.n1(x)
        w = self.qkv.weight
        kv = F.linear(h, w[d:]).view(b, t, 2, self.heads, hd).unbind(2)
        q = F.linear(h[:, :1], w[:d]).view(b, 1, self.heads, hd)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), kv[0].transpose(1, 2), kv[1].transpose(1, 2), attn_mask=keep
        )
        y = x[:, 0] + self.out(a.reshape(b, d))
        return self._mlp_query(y)

    def forward_query(self, x: torch.Tensor, at: torch.Tensor, attn: Varlen) -> torch.Tensor:
        """`forward_packed`'s outputs at query token indices `at` only, `[len(at), D]`."""
        n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, 3, self.heads, d // self.heads).unbind(1)
        y = x[at] + self.out(attn(q[at], k, v).reshape(len(at), d))
        return self._mlp_query(y)

    def _mlp_query(self, y: torch.Tensor) -> torch.Tensor:
        """Run the SwiGLU MLP on query tokens `y` (fp32 under fp16 autocast to avoid overflow)."""
        dev = y.device.type
        if torch.is_autocast_enabled(dev) and torch.get_autocast_dtype(dev) == torch.float16:
            with torch.autocast(dev, enabled=False):
                y = y.float()
                h = self.n2(y)
                return y + self.w2(F.silu(self.w1(h)) * self.v(h))
        h = self.n2(y)
        return y + self.w2(F.silu(self.w1(h)) * self.v(h))


class PolicyHead(nn.Module):
    """`[h_option; h_state; e_kind] -> hidden -> 1`, split across three projections."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.opt = nn.Linear(dim, hidden)
        self.state = nn.Linear(dim, hidden, bias=False)
        self.kind = nn.Linear(dim, hidden, bias=False)
        self.out = nn.Linear(hidden, 1)
        nn.init.uniform_(self.out.weight, -0.01, 0.01)
        nn.init.zeros_(self.out.bias)

    def forward(
        self, h_opt: torch.Tensor, h_state: torch.Tensor, e_kind: torch.Tensor
    ) -> torch.Tensor:
        z = F.silu(self.opt(h_opt) + self.kind(e_kind) + self.state(h_state)[:, None, :])
        with torch.autocast(z.device.type, enabled=False):
            return F.linear(z.float(), self.out.weight, self.out.bias).squeeze(-1)

    def forward_packed(
        self, h_opt: torch.Tensor, h_state: torch.Tensor, e_kind: torch.Tensor, row: torch.Tensor
    ) -> torch.Tensor:
        """`forward` on packed options: `h_opt`, `e_kind` `[n, D]`, `h_state` `[B, D]`, `row` `[n]`."""
        z = F.silu(self.opt(h_opt) + self.kind(e_kind) + self.state(h_state)[row])
        with torch.autocast(z.device.type, enabled=False):
            return F.linear(z.float(), self.out.weight, self.out.bias).squeeze(-1)


class ValueModule(nn.Module):
    """Value module over `[trunk residual stream; optional extra tokens]`, read at token 0."""

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            Block(cfg.dim, cfg.n_heads, cfg.ffn) for _ in range(cfg.value_layers)
        )
        self.norm = nn.RMSNorm(cfg.dim)
        self.v_combat = nn.Linear(cfg.dim, 1)
        self.v_run = nn.Linear(cfg.dim, 1)
        for head in (self.v_combat, self.v_run):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self, x: torch.Tensor, pad: torch.Tensor, e_priv: torch.Tensor, ppad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([x, e_priv.to(x.dtype)], 1)
        keep = ~torch.cat([pad, ppad], 1)[:, None, None, :]
        for blk in self.blocks[:-1]:
            z = blk(z, keep)
        z0 = self.blocks[-1].forward_first(z, keep) if len(self.blocks) else z[:, 0]
        with torch.autocast(z0.device.type, enabled=False):
            hs = self.norm(z0.float())
            vc = F.linear(hs, self.v_combat.weight, self.v_combat.bias).squeeze(-1)
            vr = F.linear(hs, self.v_run.weight, self.v_run.bias).squeeze(-1)
        return vc, vr

    def forward_packed(
        self, x: torch.Tensor, e_priv: torch.Tensor, pb: Any, mode: str = "auto"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = x.new_empty((x.shape[0] + e_priv.shape[0], x.shape[1]))
        z[pb.h_dst] = x
        z[pb.p_dst] = e_priv.to(x.dtype)
        b = pb.n_real
        nz = int(z.shape[0])
        at = pb.vcu[:-1].long()
        full = Varlen(pb.vcu, pb.vcu, pb.vmax_len, pb.vmax_len, nz, nz, mode)
        for blk in self.blocks[:-1]:
            z = blk.forward_packed(z, full)
        if len(self.blocks):
            one = torch.arange(b + 1, dtype=torch.int32, device=z.device)
            z0 = self.blocks[-1].forward_query(
                z, at, Varlen(one, pb.vcu, 1, pb.vmax_len, b, nz, mode)
            )
        else:
            z0 = z[at]
        with torch.autocast(z0.device.type, enabled=False):
            hs = self.norm(z0.float())
            vc = F.linear(hs, self.v_combat.weight, self.v_combat.bias).squeeze(-1)
            vr = F.linear(hs, self.v_run.weight, self.v_run.bias).squeeze(-1)
        return vc, vr


__all__ = [
    "Block",
    "NetConfig",
    "PolicyHead",
    "ValueModule",
    "Varlen",
    "flash_attn_ok",
]
