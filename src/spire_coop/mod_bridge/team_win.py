"""Optional Global B2 team run prediction, independent of the action policy."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import torch

from spire_coop.models.mp_student import CentralizedTeamCritic, TeamCriticExtras
from spire_coop.models.solo_student import SpireToE2EStudent
from spire_coop.models.team_features import attach_team_features


class TeamWinPredictor:
    """Run the training critic's dense path on CPU, at most once per two seconds."""

    def __init__(self, critic: CentralizedTeamCritic, backend: Any) -> None:
        self.critic = critic.eval().requires_grad_(False)
        self.backend = backend

    @classmethod
    def load(cls, path: Path, actor: Mapping[str, Any], tokenizer: Any, catalog: Any,
             student_config: Any, team_features: bool) -> TeamWinPredictor:
        from spire_coop.mod_bridge.global_backend import GlobalB2PolicyBackend, remap_ids_weight_for_vocab_growth
        from spire_coop.mod_bridge.device import InferenceDevice

        # The training source digest differs from the bf16 release export.
        def sha256(file: Path) -> str:
            with file.open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest()

        from spire_coop.models.wc580 import ACTOR_SHA256
        # The cal4 file carries its own complete Step 112 encoder. Never load
        # WC580 weights into it. Show it as a legacy reference on the new policy.
        if sha256(path) not in {
            "ea30034eac86df9a355f1263ace09b50dd4c156f66f0e014af2f91322315a887",
            ACTOR_SHA256,
        }:
            raise ValueError("unsupported actor for the independent Step 112 cal4 estimator")
        bundled = Path(__file__).resolve().parents[3] / "critic.pt"
        ckpt = bundled if bundled.is_file() else path.with_name("critic.pt")
        critic_hash = sha256(ckpt)
        if critic_hash != "0b5b095e11d0e38a5c5f73c149fdddd053c7e28f13a86857898e29616ac0e6d1":
            raise ValueError("invalid Step 112 cal4 digest")
        state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
        if (state.get("format") != "team_global_b2_critic/1" or not state.get("actor_exact_match")
                or state.get("actor_step") != 112 or state.get("critic_update") != 4
                or state.get("vocab_hash") != actor["vocab_hash"] or state.get("team_features") != team_features):
            raise ValueError("incompatible Step 112 critic")
        sd = state["critic_state_dict"]

        # Separate encoder: the last blocks and team feature hooks belong to the critic.
        encoder = SpireToE2EStudent(tokenizer.layout, catalog, student_config)
        if team_features:
            attach_team_features(encoder, tokenizer.layout)
        critic = CentralizedTeamCritic(
            tokenizer.layout, None, pretrained_encoder=encoder, freeze_backbone=True,
            unfreeze_top_k=state["unfreeze_top_k"], use_value_norm=False,
            value_bins=state["value_bins"], value_vmin=state["value_vmin"],
            value_vmax=state["value_vmax"], value_sigma=state["value_sigma"],
        )
        sd = remap_ids_weight_for_vocab_growth(
            sd, registry=actor.get("vocab_registry"), tok_cfg=tokenizer.config,
            live_layout=tokenizer.layout, key="encoder.ids.weight",
        )
        critic.load_state_dict(sd, strict=True)
        # Keep tokenizer scratch buffers independent of concurrent policy inference.
        from spire.tokenize import Tokenizer

        # Reuse exactly the actor's advisor encoding and legal-mask logic on the critic encoder.
        backend = GlobalB2PolicyBackend(
            encoder, Tokenizer(tokenizer.vocab, tokenizer.config),
            device=InferenceDevice("cpu", "fp32", torch.get_num_threads()),
            vocab_hash=int(tokenizer.vocab.hash), catalog_hash=int(getattr(catalog, "hash", 0) or 0),
            team_features=team_features,
        )
        instance = cls(critic, backend)
        instance.critic_hash = critic_hash
        return instance

    @torch.inference_mode()
    def predict(self, spob: bytes, seat: int) -> float:
        from spire.proto import parse_frame
        from spire.schema import G, Kind
        from spire_coop.mod_bridge.global_backend import _set_acting_seat

        frame = parse_frame(spob)
        n = int(frame.gvals[G.N_SEATS])
        if not 2 <= n <= 4 or not 0 <= seat < n:
            raise ValueError("expected a multiplayer team frame")
        combat = bool(frame.gvals[G.IN_COMBAT]) and int(frame.kind) == int(Kind.COMBAT)
        if combat:
            frame = parse_frame(_set_acting_seat(spob, -1))
        enc = self.backend._encode(frame, seat, global_combat=combat, mode="advisor")
        batch = self.backend._tok.collate([enc.sample])
        batch["act_mask"][0, :len(enc.legal)] &= torch.from_numpy(enc.legal)
        # Combat frame has global acting seat -1, but cal4 is conditioned on the requesting seat.
        extras = TeamCriticExtras(n_seats=torch.tensor([n]), acting_seat=torch.tensor([seat]))
        out = self.critic(batch, extras, bf16=False)
        if not math.isfinite(out.pwin_logit.item()):
            raise ValueError("non-finite team win logit")
        return float(out.pwin_logit.sigmoid().item())
