"""SpireToE2EStudent: Native SpireHost Tokenizer Front-End + mopd_13M E2ENet Trunk.

Architecture (approved in `native_encoding_design.md` v3, Plan A):
  1. Reuses `spire.tokenize.Tokenizer` (C++ `_native` fast path) verbatim so the student
     reads the exact same SpireHost wire frames & tables as the 6 SpireNet teachers
     (`FORECAST`, `CALC`, `AHEAD`, `STRUCT_REF`, `PUB_*`), with 1-to-1 action alignment
     against `Table.ACTIONS` (zero converter patches, zero `sts2-rs`, zero `unmapped`).
  2. Front-end (`SpireFrontEnd`):
     - `FeatureDecoder(layout)` + `StaticPrior(layout, catalog, d_id=768, d_static=128)`
     - `ids = nn.Embedding(layout.n_learned, 768, padding_idx=0)` (1-to-1 warm-started from `mopd_13M`)
     - `in_proj = nn.Linear(768 + fc_lo, 768)` initialized with `weight[:, :768] = I_768`
     - `forecast_in/gate`, `calc_in/gate`, `ahead_in/gate` (all initialized active/trainable)
     - `StructuredObsModule(layout, d_model=768, d_id=768)` + `PublicInputsV2Module(layout, d_model=768, d_id=768)`
     - `CleanGeneralMech(layout, catalog, d_model=768)` (Table 1.5b KEPT general sub-features only;
       zero hardcoded entity-name lists, zero `F_FIX_*`)
     - Independent Power Token promotion (`promote_powers=True`): active `Ent.POWER` kids (after
       `phi_var`, `StructuredObs`, `PublicInputsV2`, and `CleanGeneralMech` Power buckets/tags) are
       promoted out of `phi_kid` pooling into first-class Transformer tokens `[B, P_max, 768]`
       with owner-creature conditioning `power_owner_proj(P_tok[owner_tok])`.
     - `in_norm = nn.RMSNorm(768)` whose affine `weight` is calibrated by `migrate_mopd13m.py` so
       `RMS(encoder_out) / RMS(mopd_13M_trunk_in) == 1.0`.
  3. Inherited `mopd_13M` Trunk & Heads (`56.87M` checkpoint, `97.1%` params reused directly):
     - `blocks`: 6 layers of `ppo.e2e.net.Block(dim=768, heads=12, ffn=2048)` (SwiGLU + RMSNorm)
     - `norm`: `nn.RMSNorm(768)`
     - `kind`: `nn.Embedding(128, 768)` (mapped cleanly from `(Verb, tgt_row>=0, Kind, KindSub, in_combat)`)
     - `head_combat`, `head_ooc`: `ppo.e2e.net.PolicyHead(dim=768, hidden=512)`
     - `value`: `ppo.e2e.net.ValueModule(NetConfig(...))`
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from spire_coop.models.backbone import Block, NetConfig, PolicyHead, ValueModule
from spire.model import (
    AHEAD_INIT_SEED,
    CALC_INIT_SEED,
    StaticPrior,
    _norm_mlp,
    _take,
    ahead_init,
    calc_type_rows,
    embedding_bag_sum,
)
from spire.public_inputs_v2 import PublicInputsV2Module
from spire.schema import ActionCol, CardSelectSub, G, Kind, Verb
from spire.structured_obs import StructuredObsModule
from spire.tokenize import (
    CALC_ENTS,
    CYCLE_BAN_SLOTS,
    N_ENT_CALC,
    Batch,
    Ent,
    FeatureDecoder,
    TokenLayout,
    TokenizerConfig,
)
from spire.vocab import Catalog, Vocab

from spire_coop.models.clean_mech import CleanGeneralMech, DROPPED_TEACHER_FEATURES, KEPT_GENERAL_FEATURES

STUDENT_FORMAT = "spire_e2e_student/1"
STUDENT_INIT_SEED = 0x53504532  # "SPE2"


def make_student_tokenizer_config() -> TokenizerConfig:
    """Canonical SpireHost TokenizerConfig shared across all 6 characters.

    Matches the union of all 6 SpireNet teacher tokenizer settings (including
    `second_boss_table`, `known_draw_positions`, `coop_features`, `mend_target`,
    `forecast`, `calc`, `route_summary`, `structured_obs`, `public_inputs_v2`).
    Accepts all 3 teacher flag regimes natively (`795` Silent, `6939` Defect,
    `15131` Ironclad/Regent/Necro/Fool) because `spire.tokenize.Tokenizer`
    handles absent `STRUCT_REF`/`PUB_*` trailer tables as 0 rows automatically.
    """
    return TokenizerConfig(
        pool_children=True,
        cycle_ban=True,
        commit_select=True,
        forecast=True,
        calc=True,
        route_summary=True,
        map_tokens="no_combat",
        second_boss_table=True,
        known_draw_positions=True,
        coop_features=True,
        mend_target=True,
        structured_obs=True,
        public_inputs_v2=True,
    )


@dataclass(frozen=True)
class StudentConfig:
    """Architecture configuration for `SpireToE2EStudent`."""

    dim: int = 768
    n_layers: int = 6
    n_heads: int = 12
    ffn: int = 2048
    head_hidden: int = 512
    value_layers: int = 1
    d_id: int = 768
    d_static: int = 128
    n_kind: int = 128
    init_std: float = 0.02
    id_dropout: float = 0.0
    promote_powers: bool = True
    use_clean_mech: bool = True
    use_structured_obs: bool = True
    use_public_inputs_v2: bool = True
    fp32_heads: bool = False
    valve: bool = False

    def to_net_config(self) -> NetConfig:
        return NetConfig(
            dim=self.dim,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            ffn=self.ffn,
            num_hidden=1024,
            head_hidden=self.head_hidden,
            value_layers=self.value_layers,
            valve=self.valve,
            fp32_heads=self.fp32_heads,
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "StudentConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"Unknown StudentConfig fields: {unknown}")
        return cls(**dict(d))


class StudentOut(NamedTuple):
    """Forward outputs of `SpireToE2EStudent` (all fp32)."""

    logits: Tensor      # [B, A], -inf off act_mask
    logp: Tensor        # [B, A], log-softmax over valid actions (-inf off act_mask)
    v_combat: Tensor    # [B]
    v_run: Tensor       # [B]
    value: Tensor       # [B]: v_combat if in_combat else v_run
    is_combat: Tensor   # [B] bool


def export_vocab_registry(vocab: Vocab) -> dict[str, list[str]]:
    """Serialize `spire.vocab.Vocab` categories for append-only checkpoint compatibility."""
    return {cat: list(vocab[cat].entries) for cat in vocab.categories}


def build_vocab_remap_table(
    saved_registry: Mapping[str, list[str]],
    current_vocab: Vocab,
    layout: TokenLayout,
) -> dict[str, Tensor]:
    """Map current vocab IDs to saved checkpoint IDs (unseen new IDs -> index 1 `<UNK>`).

    Used when a future game patch appends new entities without retraining from scratch.
    """
    remaps: dict[str, Tensor] = {}
    for cat in current_vocab.categories:
        cur_entries = current_vocab[cat].entries
        old_entries = saved_registry.get(cat)
        if old_entries is None:
            continue
        old_idx = {name: i for i, name in enumerate(old_entries)}
        n_rows = layout.regions[cat][1] if cat in layout.regions else len(cur_entries)
        tbl = torch.ones(max(len(cur_entries), n_rows), dtype=torch.long)  # default = 1 (<UNK>)
        tbl[0] = 0  # <PAD>
        for cid, name in enumerate(cur_entries):
            if name in old_idx:
                tbl[cid] = old_idx[name]
        remaps[cat] = tbl
    return remaps


def map_spire_action_to_e2e_kind(
    verb: Tensor,
    has_tgt: Tensor,
    g_kind: Tensor,
    g_kind_sub: Tensor,
    in_combat: Tensor,
) -> Tensor:
    """Vectorized pure-protocol mapping `(Verb, has_tgt, G.KIND, G.KIND_SUB, in_combat)` -> E2E `kind` id.

    Maps directly into `mopd_13M`'s pretrained `self.kind` (`128 x 768`) embedding table (`ppo.e2e.contracts.AK`).
    Zero hardcoded entity names, zero Python loops.
    """
    k = torch.zeros_like(verb, dtype=torch.long)
    v = verb.long()
    gk = g_kind.long()
    gks = g_kind_sub.long()
    ic = in_combat.bool()
    ht = has_tgt.bool()

    # Combat & universal verbs
    k = torch.where(v == int(Verb.END_TURN), 3, k)
    k = torch.where(v == int(Verb.UNDO_END_TURN), 8, k)
    k = torch.where(v == int(Verb.PLAY_CARD), torch.where(ht, 2, 1), k)
    k = torch.where(
        v == int(Verb.USE_POTION),
        torch.where(ic, torch.where(ht, 5, 4), 54),
        k,
    )
    k = torch.where(v == int(Verb.DISCARD_POTION), 55, k)
    k = torch.where(v == int(Verb.TRAVEL), 16, k)

    # SELECT_CARD: combat CHOOSE (6) vs OOC deck select kinds (36..40)
    ooc_sel = torch.full_like(k, 40)  # GRANT_DECK_CARD default
    ooc_sel = torch.where(gks == int(CardSelectSub.DECK_REMOVAL), 36, ooc_sel)
    ooc_sel = torch.where(gks == int(CardSelectSub.DECK_UPGRADE), 37, ooc_sel)
    ooc_sel = torch.where(gks == int(CardSelectSub.DECK_TRANSFORM), 38, ooc_sel)
    ooc_sel = torch.where(gks == int(CardSelectSub.DECK_ENCHANT), 39, ooc_sel)
    k = torch.where(v == int(Verb.SELECT_CARD), torch.where(ic, 6, ooc_sel), k)

    # CONFIRM_SELECTION
    k = torch.where(v == int(Verb.CONFIRM_SELECTION), torch.where(ic, 7, 41), k)

    # CANCEL / SKIP / PROCEED
    is_skip = (v == int(Verb.CANCEL)) | (v == int(Verb.SKIP)) | (v == int(Verb.PROCEED))
    ooc_skip = torch.full_like(k, 28)  # LEAVE default
    ooc_skip = torch.where(gk == int(Kind.CARD_REWARD), 18, ooc_skip)
    ooc_skip = torch.where(gk == int(Kind.TREASURE), 51, ooc_skip)
    ooc_skip = torch.where(gk == int(Kind.REWARD), 47, ooc_skip)
    k = torch.where(is_skip, torch.where(ic, 7, ooc_skip), k)

    # CHOOSE_OPTION by screen Kind
    opt_k = torch.full_like(k, 32)  # EVENT_CHOICE default
    opt_k = torch.where(gk == int(Kind.REST), 29, opt_k)
    opt_k = torch.where(gk == int(Kind.SHOP), 24, opt_k)
    opt_k = torch.where(gk == int(Kind.REWARD), 21, opt_k)
    opt_k = torch.where(gk == int(Kind.TREASURE), 33, opt_k)
    opt_k = torch.where(gk == int(Kind.BUNDLE), 20, opt_k)
    opt_k = torch.where(gk == int(Kind.CARD_REWARD), 19, opt_k)
    k = torch.where(v == int(Verb.CHOOSE_OPTION), opt_k, k)

    # PICK_OFFER_CARD / OPEN_CHEST / CRYSTAL_CLICK
    k = torch.where(v == int(Verb.PICK_OFFER_CARD), 17, k)
    k = torch.where(v == int(Verb.OPEN_CHEST), 33, k)
    k = torch.where(v == int(Verb.CRYSTAL_CLICK), 53, k)
    return k


def apply_cycle_ban_mask(act_mask: Tensor, history: Tensor | None) -> Tensor:
    """Apply `spire.cycle.CycleBan` slots stored in `batch['history'][:, -CYCLE_BAN_SLOTS:]`.

    Matches SpireNet teachers' `rules_mode='free'` legal set (`spire/rules.py:free_legal`):
      - Positive slot `k > 0` bans action index `k - 1`.
      - Negative slot `-(row + 1)` is the removal-rule hint in `free` mode and does NOT mask other actions.
      - Never masks all legal actions (falls back to `act_mask` on any row where all actions would be banned).
    """
    if history is None or history.shape[1] < CYCLE_BAN_SLOTS:
        return act_mask
    bans = history[:, -CYCLE_BAN_SLOTS:]
    A = act_mask.shape[1]
    action_ids = torch.arange(1, A + 1, device=act_mask.device, dtype=bans.dtype)
    banned = (action_ids[None, :, None] == bans[:, None, :]).any(dim=2)
    masked = act_mask & ~banned
    # Safety guard: if a row would lose all legal actions, retain original `act_mask`
    has_any = masked.any(dim=1, keepdim=True)
    return torch.where(has_any, masked, act_mask)
class SpireToE2EStudent(nn.Module):
    """Unified SpireHost-native student combining SpireNet's Tokenizer front-end with `mopd_13M`'s E2ENet Trunk."""

    id_droppable: Tensor

    def __init__(
        self,
        layout: TokenLayout,
        catalog: Catalog | None,
        cfg: StudentConfig | None = None,
    ) -> None:
        super().__init__()
        if catalog is not None and catalog.vocab.hash != layout.vocab_hash:
            raise ValueError("catalog and layout were built from different vocabularies")
        self.cfg = cfg or StudentConfig()
        self.layout_hash = layout.vocab_hash
        self.bf16 = False
        self.amp_dtype = torch.bfloat16
        self.bag_atomic = False
        self._eval_static_cache: tuple[torch.device, torch.dtype, int, Tensor] | None = None
        self._eval_table_cache: tuple[torch.device, torch.dtype, int, int, Tensor] | None = None

        d = self.cfg.dim
        d_id = self.cfg.d_id

        # ---- 1. SpireHost Front-End (reusing `spire.tokenize` FeatureDecoder + StaticPrior + protocol modules) ----
        self.decoder = FeatureDecoder(layout)
        self.ids = nn.Embedding(layout.n_learned, d_id, padding_idx=0)
        self.static = StaticPrior(layout, catalog, d_id, self.cfg.d_static)

        droppable = torch.zeros(layout.n_rows, dtype=torch.bool)
        for cat in self.static.cats:
            off, rows = layout.regions[cat]
            droppable[off : off + rows] = True
        self.register_buffer("id_droppable", droppable, persistent=False)

        self.type_emb = nn.Embedding(layout.n_types, d)
        self._fc_lo, self._fc_hi = layout.forecast_cols
        self._cc_lo, self._cc_hi = layout.calc_cols
        self._ah_lo, self._ah_hi = layout.ahead_cols

        self.in_proj = nn.Linear(d_id + self._fc_lo, d)
        self.link_own = nn.Linear(d, d, bias=False)
        self.link_rel = nn.Linear(d, d, bias=False)
        self.phi_var = _norm_mlp(d, d)
        self.phi_kid = _norm_mlp(d, d)

        # FORECAST / CALC / AHEAD projections & learnable gates
        self.forecast_in: nn.Linear | None = None
        self.forecast_gate: nn.Parameter | None = None
        if layout.forecast:
            self.forecast_in = nn.Linear(self._fc_hi - self._fc_lo, d, bias=False)
            self.forecast_gate = nn.Parameter(torch.full((), 0.25))

        self.calc_in: nn.Linear | None = None
        self.calc_gate: nn.Parameter | None = None
        if layout.calc:
            self.calc_in = nn.Linear(self._cc_hi - self._cc_lo, d, bias=False)
            self.calc_gate = nn.Parameter(torch.full((len(CALC_ENTS),), 0.25))

        self.ahead_in: nn.Linear | None = None
        self.ahead_gate: nn.Parameter | None = None
        if layout.route_summary:
            self.ahead_in = nn.Linear(self._ah_hi - self._ah_lo, d, bias=False)
            self.ahead_gate = nn.Parameter(torch.full((), 0.25))

        # Protocol-native modules (exact same ones used by SpireNet teachers)
        self.structured_obs: StructuredObsModule | None = None
        if self.cfg.use_structured_obs and layout.structured_obs:
            self.structured_obs = StructuredObsModule(layout, d, d_id, self.cfg.init_std)

        self.public_inputs_v2: PublicInputsV2Module | None = None
        if self.cfg.use_public_inputs_v2 and layout.public_inputs_v2:
            self.public_inputs_v2 = PublicInputsV2Module(layout, d, d_id, self.cfg.init_std)

        # Curated zero-patch general Mech module (Table 1.5b KEPT features only)
        self.clean_mech: CleanGeneralMech | None = None
        if self.cfg.use_clean_mech:
            self.clean_mech = CleanGeneralMech(layout, catalog, d, self.cfg.init_std)

        # Independent Power Token promotion conditioning
        self.power_owner_proj: nn.Linear | None = None
        if self.cfg.promote_powers:
            self.power_owner_proj = nn.Linear(d, d, bias=False)

        # Trunk-input RMSNorm (weight calibrated in migrate_mopd13m.py to match mopd_13M's trunk-input RMS)
        self.in_norm = nn.RMSNorm(d)

        # ---- 2. Inherited `mopd_13M` E2ENet Trunk & Policy/Value Heads ----
        net_cfg = self.cfg.to_net_config()
        self.blocks = nn.ModuleList(
            Block(d, self.cfg.n_heads, self.cfg.ffn) for _ in range(self.cfg.n_layers)
        )
        # Inference-only split placement (mod server `--device mps-hybrid` / `dml-hybrid`):
        # when `external_trunk` is set, it runs `blocks` + `norm` on an external accelerator
        # (e.g. ONNX DirectML GPU); otherwise `trunk_device` moves `blocks` to another torch device.
        self.trunk_device: torch.device | None = None
        self.external_trunk: Any = None
        self.norm = nn.RMSNorm(d)
        self.kind = nn.Embedding(self.cfg.n_kind, d)
        self.head_combat = PolicyHead(d, self.cfg.head_hidden)
        self.head_ooc = PolicyHead(d, self.cfg.head_hidden)
        self.value = ValueModule(net_cfg)

        # Action-side adapter combining SpireHost action own embedding + pooled vars + (src, tgt, seat) token states
        self.act_refs = nn.Linear(3 * d, d, bias=False)
        self.act_norm = nn.RMSNorm(d)

        # Raw column slots needed for routing (in_combat, global kind/sub, action verb/tgt)
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_kind = layout.slot(Ent.GLOBAL, G.KIND)
        self._g_kind_sub = layout.slot(Ent.GLOBAL, "kind_sub")
        self._a_verb = layout.slot(Ent.ACTION, ActionCol.VERB)
        self._a_tgt = layout.slot(Ent.ACTION, ActionCol.TGT_ROW)

        self._init_frontend(layout)

    def _init_frontend(self, layout: TokenLayout) -> None:
        """Deterministic initialization preserving `mopd_13M` embedding basis via `in_proj[:, :d_id] = I`."""
        std = self.cfg.init_std
        g = torch.Generator().manual_seed(STUDENT_INIT_SEED)
        with torch.no_grad():
            self.ids.weight.normal_(0.0, std, generator=g)
            self.ids.weight[0].zero_()
            self.type_emb.weight.normal_(0.0, std, generator=g)
            self.type_emb.weight[0].zero_()

            # Identity initialization on the d_id block when d_id == dim so migrated mopd_13M IDs pass through cleanly!
            self.in_proj.weight.normal_(0.0, std, generator=g)
            if self.cfg.d_id == self.cfg.dim:
                self.in_proj.weight[:, : self.cfg.d_id].copy_(torch.eye(self.cfg.dim))
            if self.in_proj.bias is not None:
                self.in_proj.bias.zero_()

            for lin in (self.link_own, self.link_rel, self.act_refs):
                lin.weight.normal_(0.0, std, generator=g)
            if self.power_owner_proj is not None:
                self.power_owner_proj.weight.normal_(0.0, std, generator=g)

            for seq in (self.phi_var, self.phi_kid):
                for m in seq.modules():
                    if isinstance(m, nn.Linear):
                        m.weight.normal_(0.0, std, generator=g)
                        if m.bias is not None:
                            m.bias.zero_()
            for m in self.static.modules():
                if isinstance(m, nn.Linear):
                    m.weight.normal_(0.0, std, generator=g)
                    if m.bias is not None:
                        m.bias.zero_()

            if self.forecast_in is not None:
                self.forecast_in.weight.normal_(0.0, std, generator=g)
            if self.calc_in is not None:
                gc = torch.Generator().manual_seed(CALC_INIT_SEED)
                new_rows = calc_type_rows(layout.forecast)
                self.type_emb.weight[new_rows:N_ENT_CALC].copy_(
                    torch.empty(N_ENT_CALC - new_rows, self.cfg.dim).normal_(0.0, std, generator=gc)
                )
                self.calc_in.weight.copy_(
                    torch.empty(self.calc_in.weight.shape).normal_(0.0, std, generator=gc)
                )
            if self.ahead_in is not None:
                row, w = ahead_init(self.cfg.dim, self.ahead_in.weight.shape, std)
                self.type_emb.weight[int(Ent.AHEAD)].copy_(row)
                self.ahead_in.weight.copy_(w)

            if self.structured_obs is not None:
                self.structured_obs.reset_deterministic(std)
            if self.public_inputs_v2 is not None:
                self.public_inputs_v2.reset_deterministic(std)
            if self.clean_mech is not None:
                self.clean_mech._reset_deterministic(std)

            self.in_norm.weight.fill_(1.0)
            self.act_norm.weight.fill_(1.0)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def train(self, mode: bool = True) -> "SpireToE2EStudent":
        self._eval_static_cache = None
        self._eval_table_cache = None
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._eval_static_cache = None
        self._eval_table_cache = None
        super()._load_from_state_dict(*args, **kwargs)

    def _static_version_sig(self) -> int:
        return sum(-1 if p.is_inference() else int(p._version) for p in self.static.parameters())

    def _get_static_rows(self, like: Tensor) -> Tensor:
        if (not self.training) and (not torch.is_grad_enabled()):
            sver = self._static_version_sig()
            c = self._eval_static_cache
            if c is not None and c[0] == like.device and c[1] == like.dtype and c[2] == sver:
                return c[3]
            rows = self.static(like)
            self._eval_static_cache = (like.device, like.dtype, sver, rows)
            return rows
        return self.static(like)

    def _get_id_table(self) -> Tensor:
        w = self.ids.weight
        if (not self.training) and (not torch.is_grad_enabled()):
            wver = -1 if w.is_inference() else int(w._version)
            sver = self._static_version_sig()
            c = self._eval_table_cache
            if (
                c is not None
                and c[0] == w.device
                and c[1] == w.dtype
                and c[2] == wver
                and c[3] == sver
            ):
                return c[4]
            tbl = torch.cat([w, self._get_static_rows(w)], dim=0)
            self._eval_table_cache = (w.device, w.dtype, wver, sver, tbl)
            return tbl
        return torch.cat([w, self._get_static_rows(w)], dim=0)

    def _autocast(self, device: torch.device, bf16: bool | None) -> torch.autocast:
        on = self.bf16 if bf16 is None else bool(bf16)
        return torch.autocast(device.type, dtype=self.amp_dtype, enabled=on)

    def encode_trunk_input(self, batch: Batch) -> dict[str, Any]:
        """Run the SpireHost front-end up to the `mopd_13M` Trunk input.

        Returns a dict containing:
          - `x_tr`       : [B, T_tr, D] input tensor entering `self.blocks[0]`
          - `tr_mask`    : [B, T_tr] bool mask (True = valid token)
          - `T`          : int base token count (before promoted power tokens)
          - `P_max`      : int number of promoted power token slots (0 if none)
          - `P_act`      : [B*A, D] pre-trunk action embeddings (with pooled VARS)
          - `R`          : [N+1, 3] scattered relation indices
          - `a0`, `N`    : action range bounds in `R`
          - `is_combat`  : [B] bool
          - `act_kind`   : [B, A] int64 E2E action kind IDs
          - `post_global`: [B, D] optional post-trunk global delta from `CleanGeneralMech`
        """
        tok_mask, act_mask = batch["tok_mask"], batch["act_mask"]
        B, T = tok_mask.shape
        A = act_mask.shape[1]
        Nk, Nv = batch["kid_mask"].shape[0], batch["var_mask"].shape[0]
        BT = B * T
        k0, v0, a0 = BT, BT + Nk, BT + Nk + Nv
        N = a0 + B * A
        d = self.cfg.dim

        types, dest = batch["types"], batch["dest"]
        raw = batch["raw"]
        rel = batch["rel"]
        edges = batch["edges"]

        # Unconditionally mask extended entity types (>= n_types=25: STRUCT_REF..PUB_PARENT_MENU)
        # to PAD=0 before FeatureDecoder / type_emb so disabling structured_obs/public_inputs_v2
        # never triggers IndexError; original unmasked `types` and `raw` still flow into
        # StructuredObsModule, PublicInputsV2Module, and CleanGeneralMech verbatim.
        dec_types = types.masked_fill(types >= self.type_emb.num_embeddings, 0)
        ids, wide = self.decoder(dec_types, raw)
        wide_ah = wide[:, self._ah_lo : self._ah_hi] if self.ahead_in is not None else None
        wide_cc = wide[:, self._cc_lo : self._cc_hi] if self.calc_in is not None else None
        wide_fc = wide[:, self._fc_lo : self._fc_hi] if self.forecast_in is not None else None
        if self.forecast_in is not None or self.calc_in is not None or self.ahead_in is not None:
            wide = wide[:, : self._fc_lo]

        p_drop = self.cfg.id_dropout
        if self.training and p_drop > 0.0 and self.static.cats:
            drop = self.id_droppable[ids] & (torch.rand(ids.shape[0], 1, device=ids.device) < p_drop)
            ids = ids.masked_fill(drop, 0)

        table = self._get_id_table()
        e_id = embedding_bag_sum(ids, table, self.bag_atomic)
        x = self.in_proj(torch.cat([e_id, wide.to(e_id.dtype)], dim=1)) + self.type_emb(dec_types)

        if self.forecast_in is not None and wide_fc is not None:
            x = torch.where((types == int(Ent.FORECAST)).unsqueeze(-1), x + self.forecast_in(wide_fc.to(x.dtype)), x)
        if self.calc_in is not None and wide_cc is not None:
            is_calc = (types >= int(Ent.TURN)) & (types <= int(Ent.ROUTE))
            x = torch.where(is_calc.unsqueeze(-1), x + self.calc_in(wide_cc.to(x.dtype)), x)
        if self.ahead_in is not None and wide_ah is not None:
            x = torch.where((types == int(Ent.AHEAD)).unsqueeze(-1), x + self.ahead_in(wide_ah.to(x.dtype)), x)

        mech_pre_delta: Tensor | None = None
        mech_post_delta: Tensor | None = None
        if self.clean_mech is not None:
            cm_ent, cm_pre, cm_post = self.clean_mech(types, raw, rel, edges, dest, B, T, x.dtype)
            x = x + cm_ent
            mech_pre_delta = cm_pre
            mech_post_delta = cm_post

        # Extension hook 1 (multiplayer / subclass): per-entity residual (e.g. relative seat embeddings)
        ext_ent = self.extra_entity_delta(batch, types, raw, rel, dest, x)
        if ext_ent is not None:
            x = x + ext_ent.to(x.dtype)

        # Scatter unpadded rows into padded layout [0..N-1], zero row N ("none"), sink row N+1
        H = x.new_zeros(N + 2, d).index_copy(0, dest, x)[: N + 1]
        R = torch.full((N + 2, 3), N, dtype=torch.long, device=x.device).index_copy(0, dest, rel)[: N + 1]
        full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
        full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)

        # Extract per-sample GLOBAL fields (token 0 of each sample is always Ent.GLOBAL)
        g_idx = torch.arange(B, device=x.device) * T
        g_raw = full_raw[g_idx]
        is_combat = g_raw[:, self._g_in_combat] != 0
        g_kind = g_raw[:, self._g_kind]
        g_kind_sub = g_raw[:, self._g_kind_sub] & 15

        # Extract per-action E2E action kind IDs [B, A] (overridable for PLAY_ALLY/POTION_ALLY/WAIT)
        a_raw = full_raw[a0:N]
        act_kind = self.map_action_kind(batch, a_raw, g_raw, is_combat, B, A)

        # Relations: owner + related-entity links
        Ne = edges.shape[0]
        idx = torch.cat([R[:BT, 0], R[:BT, 1], R[k0:v0, 1], edges[:, 1]])
        g_own, g_rel = _take(H, idx, idx < N).split([BT, BT + Nk + Ne])
        l_tok, l_kid, l_edge = self.link_rel(g_rel).split([BT, Nk, Ne])
        tok = H[:BT] + self.link_own(g_own) + l_tok
        kid = H[k0:v0] + l_kid
        edge = self.type_emb(edges[:, 2] + int(Ent.EDGE_OUT)) + l_edge

        # Pooling stage 1: VARS -> tokens / kids / actions
        dev_p = tok.device
        p_sink = 256 if dev_p.type == "cuda" else 1
        var_idx = R[v0:a0, 0]
        var_sink = N + (torch.arange(Nv, device=dev_p) & (p_sink - 1))
        var_dst = torch.where(var_idx < N, var_idx, var_sink)
        var_delta = tok.new_zeros(N + p_sink, d).index_add(0, var_dst, self.phi_var(H[v0:a0]).to(tok.dtype))
        P_v0 = torch.cat([tok, kid], dim=0) + var_delta[:v0]
        P_act = H[a0:N] + var_delta[a0:N]

        tok_types, kid_type_only = full_types[:BT], full_types[k0:v0]
        tok_raw, kid_raw = full_raw[:BT], full_raw[k0:v0]
        if self.structured_obs is not None:
            P_v0 = self.structured_obs.apply_struct_refs_v0(
                P_v0, kid_type_only, kid_raw, R[k0:v0, 0], R[:, 0], table, T, BT, v0, N
            )
        if self.public_inputs_v2 is not None:
            P_v0 = self.public_inputs_v2.apply_pre_kid_v0(
                P_v0, kid_type_only, kid_raw, R[k0:v0, 0], R[:, 0], table, T, BT, v0, N
            )

        # Pooling stage 2: non-promoted kids + map edges -> tokens
        pooled = self.phi_kid(torch.cat([P_v0[k0:v0], edge.to(P_v0.dtype)], dim=0))
        kid_type = torch.cat([kid_type_only, types.new_zeros(Ne)])

        if self.forecast_gate is not None:
            pooled = torch.where(
                (kid_type == int(Ent.FORECAST)).unsqueeze(-1),
                self.forecast_gate.to(pooled.dtype) * pooled,
                pooled,
            )
        if self.calc_gate is not None:
            for ci, ce in enumerate(CALC_ENTS):
                pooled = torch.where(
                    (kid_type == int(ce)).unsqueeze(-1),
                    self.calc_gate[ci].to(pooled.dtype) * pooled,
                    pooled,
                )
        if self.ahead_gate is not None:
            pooled = torch.where(
                (kid_type == int(Ent.AHEAD)).unsqueeze(-1),
                self.ahead_gate.to(pooled.dtype) * pooled,
                pooled,
            )
        # Unconditionally exclude Ent.STRUCT_REF..PUB_* (>=25) from generic phi_kid pooling;
        # they are handled exclusively by StructuredObsModule / PublicInputsV2Module / CleanGeneralMech.
        pooled = torch.where((kid_type >= int(Ent.STRUCT_REF)).unsqueeze(-1), pooled.new_zeros(()), pooled)
        if self.cfg.promote_powers:
            # Promoted powers enter the Transformer directly instead of being collapsed into creature tokens
            pooled = torch.where((kid_type == int(Ent.POWER)).unsqueeze(-1), pooled.new_zeros(()), pooled)

        ke_idx = torch.cat([R[k0:v0, 0], edges[:, 0]])
        ke_sink = BT + (torch.arange(Nk + Ne, device=dev_p) & (p_sink - 1))
        ke_dst = torch.where(ke_idx < BT, ke_idx, ke_sink)
        P_tok = P_v0[:BT] + P_v0.new_zeros(BT + p_sink, d).index_add(0, ke_dst, pooled.to(P_v0.dtype))[:BT]

        if self.structured_obs is not None:
            P_tok = self.structured_obs.apply_forecast_grouping_tok(
                P_tok, kid_type_only, kid_raw, R[k0:v0, 0], table, BT, N
            )
            P_tok = self.structured_obs.apply_aoe_var_binding_tok(
                P_tok, H[v0:a0], R[v0:a0, 0], R[v0:a0, 1], BT, N
            )
        if self.public_inputs_v2 is not None:
            P_tok = self.public_inputs_v2.apply_post_kid_tok(
                P_tok, types, raw, dest, kid_type_only, kid_raw, R[k0:v0, 0], table, T, BT, B, N,
                tok_types=tok_types, tok_raw=tok_raw,
            )

        # Inject global mech pre-trunk residual on token 0 before RMSNorm so RMS stays calibrated
        if mech_pre_delta is not None:
            P_tok = P_tok.index_add(0, g_idx, mech_pre_delta.to(P_tok.dtype))

        # Extension hook 2 (multiplayer / subclass): token-level residual before in_norm (e.g. n_seats conditioning)
        ext_tok = self.extra_token_delta(batch, P_tok, tok_types, tok_raw, g_idx, B, T)
        if ext_tok is not None:
            P_tok = P_tok + ext_tok.to(P_tok.dtype)

        h_tok = self.in_norm(P_tok).view(B, T, d)

        # Independent Power Token promotion -> [B, T + P_max, D]
        P_max = 0
        if self.cfg.promote_powers and self.power_owner_proj is not None:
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
                pow_vec = P_v0[k0 + pow_idx] + self.power_owner_proj(P_tok[pow_owner])
                pow_vec = self.in_norm(pow_vec).to(h_tok.dtype)
                h_pow = h_tok.new_zeros(B, P_max, d)
                h_pow[pow_b, slots] = pow_vec
                pow_mask = torch.zeros(B, P_max, dtype=torch.bool, device=dev_p)
                pow_mask[pow_b, slots] = True
                x_tr = torch.cat([h_tok, h_pow], dim=1)
                tr_mask = torch.cat([tok_mask, pow_mask], dim=1)
            else:
                x_tr = h_tok
                tr_mask = tok_mask
        else:
            x_tr = h_tok
            tr_mask = tok_mask

        # Extension hook 3 (multiplayer / subclass): append extra trunk tokens (e.g. teammate tokens)
        ext_tr = self.extra_trunk_tokens(batch, h_tok, tok_mask, tok_types, tok_raw, B, T)
        if ext_tr is not None:
            ext_x, ext_m = ext_tr
            x_tr = torch.cat([x_tr, ext_x.to(x_tr.dtype)], dim=1)
            tr_mask = torch.cat([tr_mask, ext_m.bool()], dim=1)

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
            "tok_types": tok_types,
            "tok_raw": tok_raw,
            "g_raw": g_raw,
            "a_raw": a_raw,
        }

    def _run_trunk_and_heads(
        self,
        enc: dict[str, Any],
        act_mask: Tensor,
        *,
        compute_value: bool,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        x_tr: Tensor = enc["x_tr"]
        tr_mask: Tensor = enc["tr_mask"]
        B, T_tr, d = x_tr.shape
        T: int = enc["T"]
        A = act_mask.shape[1]
        BT = B * T
        keep = tr_mask[:, None, None, :]

        if self.external_trunk is not None:
            h_tr = self.external_trunk(x_tr, tr_mask)
            x = h_tr
        else:
            x, keep = self.to_trunk_device(x_tr, keep)
            for blk in self.blocks:
                x = blk(x, keep)
            x = x.to(x_tr.device)
            h_tr = self.norm(x)

        post_global: Tensor | None = enc["post_global"]
        h_tok_out = h_tr[:, :T]
        if post_global is not None:
            g_idx = torch.arange(B, device=h_tr.device) * T
            h_tok_out = h_tok_out.reshape(BT, d).index_add(0, g_idx, post_global.to(h_tr.dtype)).view(B, T, d)

        # Action option representations from SpireHost action embedding + (src, tgt, seat) final token states
        R: Tensor = enc["R"]
        a0: int = enc["a0"]
        N: int = enc["N"]
        P_act: Tensor = enc["P_act"]
        ra = R[a0:N].reshape(-1)
        refs = _take(h_tok_out.reshape(BT, d), ra, ra < BT).view(B * A, 3 * d)
        h_opt = self.act_norm(P_act.to(h_tok_out.dtype) + self.act_refs(refs)).view(B, A, d)
        h_state = h_tok_out[:, 0]
        act_kind: Tensor = enc["act_kind"]

        # Extension hook 4 (multiplayer / subclass): modify/append action options (e.g. synthetic WAIT action)
        h_opt, act_kind, act_mask = self.extend_actions(enc, h_tok_out, h_state, h_opt, act_kind, act_mask)
        e_kind = self.kind(act_kind)

        if self.cfg.fp32_heads:
            with torch.autocast(h_opt.device.type, enabled=False):
                zc = self.head_combat(h_opt.float(), h_state.float(), e_kind.float())
                zo = self.head_ooc(h_opt.float(), h_state.float(), e_kind.float())
        else:
            zc = self.head_combat(h_opt, h_state, e_kind)
            zo = self.head_ooc(h_opt, h_state, e_kind)

        is_combat: Tensor = enc["is_combat"]
        logits = torch.where(is_combat[:, None], zc, zo).float().masked_fill(~act_mask, float("-inf"))

        if not compute_value:
            return logits, None, None

        x_val = x.detach() if self.cfg.valve else x
        e_priv = x_val.new_zeros(B, 0, d)
        ppad = torch.zeros(B, 0, dtype=torch.bool, device=x_val.device)
        v_combat, v_run = self.value(x_val, ~tr_mask, e_priv, ppad)
        return logits, v_combat, v_run

    def to_trunk_device(self, *tensors: Tensor) -> tuple[Tensor, ...]:
        """Moves trunk-block inputs to `self.trunk_device` (no-op when unset). The front-end runs thousands of
        tiny ops that are dispatch-bound on MPS, while the dense blocks are faster there, so `mps-hybrid` ships
        only the `[B, T_tr, D]` trunk input across and the block output back."""
        if self.trunk_device is None:
            return tensors
        return tuple(t.to(self.trunk_device) for t in tensors)

    # ---- Subclass / Multiplayer Extension Hooks (default no-ops: exact 0.0 solo delta) ----

    def extra_entity_delta(
        self,
        batch: Batch,
        types: Tensor,
        raw: Tensor,
        rel: Tensor,
        dest: Tensor,
        x: Tensor,
    ) -> Tensor | None:
        """Hook 1: optional per-unpadded-entity residual `[M, D]` (e.g. zero-init relative seat embedding)."""
        return None

    def extra_token_delta(
        self,
        batch: Batch,
        P_tok: Tensor,
        tok_types: Tensor,
        tok_raw: Tensor,
        g_idx: Tensor,
        B: int,
        T: int,
    ) -> Tensor | None:
        """Hook 2: optional pre-`in_norm` token residual `[B*T, D]` (e.g. zero-init `n_seats` conditioning)."""
        return None

    def extra_trunk_tokens(
        self,
        batch: Batch,
        h_tok: Tensor,
        tok_mask: Tensor,
        tok_types: Tensor,
        tok_raw: Tensor,
        B: int,
        T: int,
    ) -> tuple[Tensor, Tensor] | None:
        """Hook 3: optional extra tokens `(x_extra [B, K, D], mask_extra [B, K])` appended before `blocks`
        (e.g. zero-init teammate summary tokens). Post-trunk `h_tr[:, :T]` automatically isolates base tokens."""
        return None

    def map_action_kind(
        self,
        batch: Batch,
        a_raw: Tensor,
        g_raw: Tensor,
        is_combat: Tensor,
        B: int,
        A: int,
    ) -> Tensor:
        """Hook 4a: map SpireHost action rows -> `self.kind` IDs `[B, A]` in `[0, n_kind)`.
        Spare IDs in `self.kind` (size 128, zero-init in `mopd_13M`): 9=PLAY_ALLY, 10=POTION_ALLY, 11..15/58..127=spare (e.g. WAIT)."""
        g_kind = g_raw[:, self._g_kind]
        g_kind_sub = g_raw[:, self._g_kind_sub] & 15
        a_verb = a_raw[:, self._a_verb].view(B, A)
        a_has_tgt = (a_raw[:, self._a_tgt] >= 0).view(B, A)
        return map_spire_action_to_e2e_kind(
            a_verb,
            a_has_tgt,
            g_kind[:, None].expand(B, A),
            g_kind_sub[:, None].expand(B, A),
            is_combat[:, None].expand(B, A),
        )

    def extend_actions(
        self,
        enc: dict[str, Any],
        h_tok_out: Tensor,
        h_state: Tensor,
        h_opt: Tensor,
        act_kind: Tensor,
        act_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Hook 4b: optionally append/modify action candidates `(h_opt [B, A', D], act_kind [B, A'], act_mask [B, A'])`
        (e.g. append a synthetic `WAIT` action with spare `kind` ID and zero-init option embedding)."""
        return h_opt, act_kind, act_mask

    def policy(self, batch: Batch, *, bf16: bool | None = None, apply_cycle_ban: bool = False) -> Tensor:
        """Inference-only policy logits [B, A] (fp32, -inf off legal act_mask)."""
        dev = batch["tok_mask"].device
        act_mask = apply_cycle_ban_mask(batch["act_mask"], batch.get("history")) if apply_cycle_ban else batch["act_mask"]
        with self._autocast(dev, bf16):
            enc = self.encode_trunk_input(batch)
            logits, _, _ = self._run_trunk_and_heads(enc, act_mask, compute_value=False)
            return logits

    def forward(self, batch: Batch, *, bf16: bool | None = None, apply_cycle_ban: bool = False) -> StudentOut:
        """Full forward pass returning logits, fp32 logp, v_combat, v_run, value, is_combat."""
        dev = batch["tok_mask"].device
        act_mask = apply_cycle_ban_mask(batch["act_mask"], batch.get("history")) if apply_cycle_ban else batch["act_mask"]
        with self._autocast(dev, bf16):
            enc = self.encode_trunk_input(batch)
            logits, v_combat, v_run = self._run_trunk_and_heads(enc, act_mask, compute_value=True)
        assert v_combat is not None and v_run is not None
        logp = torch.log_softmax(logits.float(), dim=-1)
        is_combat: Tensor = enc["is_combat"]
        value = torch.where(is_combat, v_combat, v_run)
        return StudentOut(logits=logits, logp=logp, v_combat=v_combat, v_run=v_run, value=value, is_combat=is_combat)


__all__ = [
    "DROPPED_TEACHER_FEATURES",
    "KEPT_GENERAL_FEATURES",
    "STUDENT_FORMAT",
    "SpireToE2EStudent",
    "StudentConfig",
    "StudentOut",
    "apply_cycle_ban_mask",
    "build_vocab_remap_table",
    "export_vocab_registry",
    "make_student_tokenizer_config",
    "map_spire_action_to_e2e_kind",
]
