"""Public observation features for the three act-three encounters."""

import torch
from torch import nn
from spire.schema import (
    ActionCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    PowerCol,
    IntentCol,
    SeatCol,
    Verb,
    Zone,
)
from spire.tokenize import Ent


class BossFeatures(nn.Module):
    columns = (
        "subject_first",
        "subject_second",
        "subject_third",
        "intangible",
        "nemesis_open",
        "queen_guarded",
        "queen_alone",
        "guard_alive",
        "guard_health",
        "aeonglass",
        "wither_countdown",
        "wither_next_play",
        "status_intent",
        "wither_hand",
        "wither_draw",
        "wither_discard",
        "wither_upgrades",
        "domain_wither",
        "target_capped_attack",
        "target_capped_energy",
        "target_open_attack",
        "target_queen_guarded",
        "target_guard",
        "play_at_wither_threshold",
        "end_turn_with_wither",
    )

    def __init__(self, layout, vocab, catalog, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(len(self.columns), dim))
        self.slot = layout.slot

        def enemy(name):
            return int(layout.creature_off[int(CreatureKind.ENEMY)]) + vocab.id("monster", name)

        self.subject, self.queen, self.guard, self.glass = map(
            enemy, ("TEST_SUBJECT", "QUEEN", "TORCH_HEAD_AMALGAM", "AEONGLASS")
        )
        self.wither = vocab.id("card", "WITHER")
        self.powers = tuple(
            vocab.id("power", x + "_POWER")
            for x in (
                "ADAPTABLE",
                "PAINFUL_STABS",
                "NEMESIS",
                "INTANGIBLE",
                "WITHERING_PRESENCE",
                "AEONGLASS_DOMINION",
            )
        )
        attack = torch.zeros(len(vocab["card"].entries), dtype=torch.bool)
        for cid, levels in catalog["categories"]["card"].items():
            if levels:
                attack[int(cid)] = levels[0]["type"] == "Attack"
        self.register_buffer("attack", attack, persistent=False)

    @torch.no_grad()
    def features(self, batch, types, raw, rel, dest):
        B, T = batch["tok_mask"].shape
        BT = B * T
        dev = raw.device
        action = types == int(Ent.ACTION)
        power = types == int(Ent.POWER)
        # Actions and pooled children live after all B*T tokens; their relations identify the game.
        ref = torch.where(action, rel[:, 2], torch.where(power, rel[:, 0], dest))
        batch_id = (ref // T).clamp(0, B - 1)

        def col(ent, k):
            return raw[:, self.slot(ent, k)].long()

        def by_token(values, index):
            return values.new_zeros((BT + 1, values.shape[1])).index_add_(
                0, index.clamp(0, BT).long(), values
            )

        def by_game(values):
            return values.new_zeros((B, values.shape[1])).index_add_(0, batch_id.long(), values)[
                batch_id.long()
            ]

        enemy = (
            (types == int(Ent.CREATURE))
            & (col(Ent.CREATURE, CreatureCol.KIND) == int(CreatureKind.ENEMY))
            & (col(Ent.CREATURE, CreatureCol.ALIVE) == 1)
        )
        model = col(Ent.CREATURE, "model")
        subject = enemy & (model == self.subject)
        queen = enemy & (model == self.queen)
        guard = enemy & (model == self.guard)
        glass = enemy & (model == self.glass)
        pid = col(Ent.POWER, PowerCol.POWER_ID)
        amount = col(Ent.POWER, PowerCol.AMOUNT)
        # Adaptable and Nemesis may be present with amount zero.
        masks = [power & (pid == key) for key in self.powers]
        status = (types == int(Ent.INTENT)) * col(Ent.INTENT, IntentCol.CARD_COUNT).clamp_min(0)
        p = by_token(torch.stack([*masks[:4], status], 1).float(), rel[:, 0])[dest.clamp(0, BT).long()]
        adapt, stabs, nem, cap = (p[:, i] > 0 for i in range(4))
        phase3 = subject & nem
        capped = enemy & cap
        opened = phase3 & ~cap
        ghp = col(Ent.CREATURE, CreatureCol.HP).float() / col(Ent.CREATURE, CreatureCol.MAX_HP).clamp_min(1)
        group = by_game(torch.stack([queen, guard, guard * ghp], 1).float())
        queen_up, guard_up = group[:, 0] > 0, group[:, 1] > 0
        guarded = queen & guard_up
        guard_live = guard & queen_up
        card = types == int(Ent.CARD)
        cid = col(Ent.CARD, CardCol.CARD_ID)
        zone = col(Ent.CARD, CardCol.ZONE)
        wither = card & (cid == self.wither)
        hand = wither & (zone == int(Zone.HAND))
        draw = wither & (zone == int(Zone.DRAW))
        discard = wither & (zone == int(Zone.DISCARD))
        live = hand | draw | discard
        count = col(Ent.CARD, CardCol.COUNT).clamp_min(1)
        level = col(Ent.CARD, CardCol.UPGRADE_LEVEL).clamp_min(0)
        seat = types == int(Ent.SEAT)
        seat_id = col(Ent.SEAT, SeatCol.SEAT)
        owner = col(Ent.CARD, CardCol.SEAT)
        piles = torch.stack([hand, draw, discard, live * level], 1).float() * count[:, None]
        by_seat = piles.new_zeros((4 * B, 4)).index_add_(
            0, 4 * batch_id.long() + owner.clamp(0, 3), piles * ((owner >= 0) & (owner < 4))[:, None]
        )
        actor = col(Ent.ACTION, ActionCol.SEAT)
        row_seat = torch.where(seat, seat_id, actor)
        seat_ok = (seat | action) & (row_seat >= 0) & (row_seat < 4)
        ix = 4 * batch_id.long() + row_seat.clamp(0, 3)
        pile = by_seat[ix] * seat_ok[:, None]
        visible = col(Ent.POWER, PowerCol.VISIBLE_MASK)
        bits = 1 << torch.arange(4, device=dev)
        clocks = by_game(((visible[:, None] & bits) != 0).float() * (masks[4] * amount.clamp_min(0))[:, None])
        countdown = clocks.gather(1, row_seat.clamp(0, 3)[:, None]).squeeze(1) * seat_ok
        threshold = countdown == 1
        domain = by_token(masks[5][:, None].float(), rel[:, 0])
        player = by_token(
            (
                (types == int(Ent.CREATURE))
                & (col(Ent.CREATURE, CreatureCol.KIND) == int(CreatureKind.PLAYER))
            )[:, None].float(),
            dest,
        )
        idx = dest.clamp(0, BT).long()
        domain_owner = player[idx, 0] * domain[idx, 0]
        attack = card & self.attack[cid.clamp(0, len(self.attack) - 1)]
        cost = col(Ent.CARD, CardCol.ENERGY_COST).clamp(0, 6)
        info = by_token(
            torch.stack([attack, attack * cost, capped, opened, guarded, guard_live], 1).float(), dest
        )
        src = info[rel[:, 0].clamp(0, BT).long()]
        target = info[rel[:, 1].clamp(0, BT).long()]
        verb = col(Ent.ACTION, ActionCol.VERB)
        play = action & (verb == int(Verb.PLAY_CARD))
        end = action & (verb == int(Verb.END_TURN))
        return torch.stack(
            [
                subject & adapt & ~stabs & ~nem,
                subject & stabs & ~nem,
                phase3,
                capped,
                opened,
                guarded,
                queen & ~guard_up,
                guard_live,
                queen * group[:, 2],
                glass,
                countdown / 6,
                threshold,
                glass * p[:, 4] / 4,
                *(x / 4 for x in pile.T),
                domain_owner,
                play * src[:, 0] * target[:, 2],
                play * src[:, 1] * target[:, 2] / 3,
                play * src[:, 0] * target[:, 3],
                play * target[:, 4],
                play * target[:, 5],
                play * threshold,
                end * (pile[:, 0] > 0),
            ],
            1,
        ).float()

    def forward(self, batch, types, raw, rel, dest, x):
        features = self.features(batch, types, raw, rel, dest)
        return (features @ self.weight).to(x.dtype)


def attach_boss_features(net, tok, catalog):
    if hasattr(net, "boss_features"):
        raise ValueError("already attached")
    original = net.extra_entity_delta
    net.boss_features = BossFeatures(tok.layout, tok.vocab, catalog, net.cfg.dim).to(
        net.type_emb.weight.device
    )

    def combined(batch, types, raw, rel, dest, x):
        base = original(batch, types, raw, rel, dest, x)
        if not torch.is_grad_enabled() and batch.get("no_boss_features", False):
            return base
        delta = net.boss_features(batch, types, raw, rel, dest, x)
        return delta if base is None else base + delta

    net.extra_entity_delta = combined
    return net.boss_features


def has_mechanic(batch, feat):
    kinds = batch["types"].numpy()
    raw = batch["raw"].numpy()
    ids = raw[kinds == int(Ent.CREATURE), feat.slot(Ent.CREATURE, "model")]
    if ((ids == feat.subject) | (ids == feat.queen) | (ids == feat.glass)).any():
        return True
    powers = raw[kinds == int(Ent.POWER), feat.slot(Ent.POWER, PowerCol.POWER_ID)]
    if ((powers == feat.powers[3]) | (powers == feat.powers[4]) | (powers == feat.powers[5])).any():
        return True
    return bool((raw[kinds == int(Ent.CARD), feat.slot(Ent.CARD, CardCol.CARD_ID)] == feat.wither).any())
