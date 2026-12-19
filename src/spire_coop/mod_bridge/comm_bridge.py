"""Conversion between Protocol v1 `teammate_comm` JSON and `MultiSeatSpireStudent` `CommPrivateOption`.

Supports both:
  1. Lossless schema-numeric entries (e.g. serialized from `PrivateScreenSnapshot` or SpireHost frames), and
  2. String-keyed entries sent by the C# client mod (`ClientDecisionBuilder.CollectTeammateComm`).

Enforces fair-play guards:
  - Never includes `acting_seat`'s own entries.
  - Never includes unopened `card_reward` options.
  - Never includes options flagged `hidden=True`.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from spire_coop.models.mp_student import CommPrivateOption

SCREEN_NAME_TO_KIND: dict[str, int] = {
    "none": 0,
    "map": 1,
    "combat": 2,
    "card_select": 3,
    "reward": 4,
    "card_reward": 5,
    "event": 6,
    "shop": 7,
    "rest": 8,
    "treasure": 9,
    "confirm": 10,
    "bundle": 11,
    "crystal": 12,
}

KIND_TO_SCREEN_NAME: dict[int, str] = {v: k for k, v in SCREEN_NAME_TO_KIND.items()}

# OptionKind constants mirroring spire.schema.OptionKind (no hard import dependency for offline tests)
_OPT_EVENT = 1
_OPT_REST = 2
_OPT_REWARD_ITEM = 3
_OPT_SHOP_ENTRY = 4
_OPT_CARD_REWARD_ALT = 5
_OPT_TREASURE_RELIC = 6
_OPT_BUNDLE = 7
_OPT_CONFIRM = 8


def _safe_vocab_id(vocab: Any | None, category: str, name: str) -> int:
    if vocab is None or not category or not name:
        return 0
    try:
        return int(vocab.id(category, name))
    except Exception:
        return 0


def wire_comm_to_comm_options(
    teammate_comm: Sequence[Mapping[str, Any]] | None,
    *,
    acting_seat: int,
    n_seats: int,
    vocab: Any | None = None,
) -> list[CommPrivateOption]:
    """Convert Protocol v1 `teammate_comm` entries into ego-relative `CommPrivateOption` tokens.

    Each returned `CommPrivateOption.seat` is relative to `acting_seat`:
    `rel_seat = (abs_seat - acting_seat) % n_seats` in `1..n_seats-1`, matching
    `CoopPolicy._predict_ego_frame` (where `ego_frame` rotates viewer -> 0).
    """
    if not teammate_comm or n_seats <= 1:
        return []

    out: list[CommPrivateOption] = []
    for entry in teammate_comm:
        abs_seat = int(entry.get("seat", -1))
        if abs_seat == acting_seat or not (0 <= abs_seat < n_seats):
            continue
        screen_name = str(entry.get("screen", "none")).lower()
        card_reward_opened = bool(entry.get("card_reward_opened", False))
        if screen_name == "card_reward" and not card_reward_opened:
            continue

        screen_kind = (
            int(entry["screen_kind"])
            if entry.get("screen_kind") is not None
            else SCREEN_NAME_TO_KIND.get(screen_name, 0)
        )
        rel_seat = (abs_seat - acting_seat) % n_seats

        for opt in entry.get("options") or ():
            if bool(opt.get("hidden", False)):
                continue

            # Lossless path when exact schema numeric fields are provided
            if "option_kind" in opt and "entity_vocab_id" in opt:
                out.append(
                    CommPrivateOption(
                        seat=rel_seat,
                        screen_kind=screen_kind,
                        option_kind=int(opt["option_kind"]),
                        entity_cat=str(opt.get("entity_cat", "")),
                        entity_vocab_id=int(opt["entity_vocab_id"]),
                        price=int(opt.get("price", -1)),
                        amount=int(opt.get("amount", 0)),
                        flags=int(opt.get("flags", 0)),
                    )
                )
                continue

            # String-keyed path from C# ClientDecisionBuilder
            kind_str = str(opt.get("kind", "")).lower()
            raw_id = str(opt.get("id", ""))
            price = int(opt["price"]) if opt.get("price") is not None else -1
            amount = int(opt.get("amount", opt.get("upgraded", 0)))
            if "flags" in opt and opt["flags"] is not None:
                flags = int(opt["flags"])
            else:
                flags = 0
                if bool(opt.get("enabled", True)) and bool(opt.get("stocked", True)):
                    flags |= 1 << 0
                if bool(opt.get("on_sale", False)):
                    flags |= 1 << 1

            option_kind = 0
            entity_cat = ""
            entity_vocab_id = 0

            if kind_str in ("card_reward", "choice_card", "offer_card"):
                option_kind = 0
                entity_cat = "card"
                entity_vocab_id = _safe_vocab_id(vocab, "card", raw_id)
            elif kind_str == "shop_card":
                option_kind = _OPT_SHOP_ENTRY
                entity_cat = "card"
                entity_vocab_id = _safe_vocab_id(vocab, "card", raw_id)
            elif kind_str == "shop_relic":
                option_kind = _OPT_SHOP_ENTRY
                entity_cat = "relic"
                entity_vocab_id = _safe_vocab_id(vocab, "relic", raw_id)
            elif kind_str == "shop_potion":
                option_kind = _OPT_SHOP_ENTRY
                entity_cat = "potion"
                entity_vocab_id = _safe_vocab_id(vocab, "potion", raw_id)
            elif kind_str in ("shop_removal", "shop_other"):
                option_kind = _OPT_SHOP_ENTRY
            elif kind_str in ("reward_relic", "offer_relic"):
                option_kind = _OPT_TREASURE_RELIC
                entity_cat = "relic"
                entity_vocab_id = _safe_vocab_id(vocab, "relic", raw_id)
            elif kind_str in ("reward_potion", "offer_potion"):
                option_kind = _OPT_REWARD_ITEM
                entity_cat = "potion"
                entity_vocab_id = _safe_vocab_id(vocab, "potion", raw_id)
            elif kind_str == "rest_option":
                option_kind = _OPT_REST
                entity_cat = "rest_option"
                entity_vocab_id = _safe_vocab_id(vocab, "rest_option", raw_id)
            elif kind_str == "event_option":
                option_kind = _OPT_EVENT
            elif kind_str == "bundle":
                option_kind = _OPT_BUNDLE
            elif kind_str == "confirm":
                option_kind = _OPT_CONFIRM
            elif kind_str == "card_reward_alt":
                option_kind = _OPT_CARD_REWARD_ALT

            out.append(
                CommPrivateOption(
                    seat=rel_seat,
                    screen_kind=screen_kind,
                    option_kind=option_kind,
                    entity_cat=entity_cat,
                    entity_vocab_id=entity_vocab_id,
                    price=price,
                    amount=amount,
                    flags=flags,
                )
            )
    return out


def private_snapshots_to_wire_comm(
    snapshots: Mapping[int, Any],
    *,
    acting_seat: int,
    n_seats: int,
) -> list[dict[str, Any]]:
    """Serialize `MultiplayerEnv` `PrivateScreenSnapshot` dict into lossless Protocol v1 `teammate_comm` JSON.

    Round-tripping through `wire_comm_to_comm_options` produces exact bit-identical `CommPrivateOption`
    instances matching `_private_snapshots_to_comm_options(..., use_rel_seat=True)`.
    """
    from spire.schema import CardCol, OptionCol, OptionKind, PotionCol, RelicCol

    if not snapshots or n_seats <= 1:
        return []

    entries: list[dict[str, Any]] = []
    for _k, snap in snapshots.items():
        abs_seat = int(snap.abs_seat)
        if abs_seat == acting_seat or not (0 <= abs_seat < n_seats):
            continue
        sk = int(snap.kind)
        screen_name = KIND_TO_SCREEN_NAME.get(sk, "none")
        opts: list[dict[str, Any]] = []

        if len(snap.offer_cards) > 0:
            for row in snap.offer_cards:
                opts.append(
                    {
                        "kind": "card_reward",
                        "option_kind": 0,
                        "entity_cat": "card",
                        "entity_vocab_id": int(row[CardCol.CARD_ID]),
                        "price": -1,
                        "amount": int(row[CardCol.UPGRADE_LEVEL]),
                        "flags": int(row[CardCol.KEYWORD_BITS]),
                        "hidden": False,
                    }
                )
        if len(snap.choice_cards) > 0:
            for row in snap.choice_cards:
                opts.append(
                    {
                        "kind": "choice_card",
                        "option_kind": 0,
                        "entity_cat": "card",
                        "entity_vocab_id": int(row[CardCol.CARD_ID]),
                        "price": -1,
                        "amount": int(row[CardCol.UPGRADE_LEVEL]),
                        "flags": 0,
                        "hidden": False,
                    }
                )
        if len(snap.offer_relics) > 0:
            for row in snap.offer_relics:
                opts.append(
                    {
                        "kind": "reward_relic",
                        "option_kind": int(OptionKind.TREASURE_RELIC),
                        "entity_cat": "relic",
                        "entity_vocab_id": int(row[RelicCol.RELIC_ID]),
                        "price": -1,
                        "amount": int(row[RelicCol.COUNTER]),
                        "flags": 0,
                        "hidden": False,
                    }
                )
        if len(snap.offer_potions) > 0:
            for row in snap.offer_potions:
                opts.append(
                    {
                        "kind": "reward_potion",
                        "option_kind": int(OptionKind.REWARD_ITEM),
                        "entity_cat": "potion",
                        "entity_vocab_id": int(row[PotionCol.POTION_ID]),
                        "price": -1,
                        "amount": 0,
                        "flags": 0,
                        "hidden": False,
                    }
                )
        if len(snap.options) > 0:
            for row in snap.options:
                opts.append(
                    {
                        "kind": "option",
                        "option_kind": int(row[OptionCol.KIND]),
                        "entity_cat": "",
                        "entity_vocab_id": 0,
                        "price": int(row[OptionCol.PRICE]),
                        "amount": int(row[OptionCol.AMOUNT]),
                        "flags": int(row[OptionCol.FLAGS]),
                        "hidden": False,
                    }
                )
        if not opts:
            continue
        entries.append(
            {
                "seat": abs_seat,
                "screen": screen_name,
                "screen_kind": sk,
                "card_reward_opened": sk == SCREEN_NAME_TO_KIND["card_reward"],
                "options": opts,
                "intention": None,
            }
        )
    entries.sort(key=lambda e: int(e["seat"]))
    return entries
