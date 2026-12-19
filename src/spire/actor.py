"""Canonical Slay the Spire 2 seed conversion helpers extracted from SpireNet `spire.actor` (MIT, YuuLuo)."""
from __future__ import annotations

from dataclasses import dataclass
import secrets
from typing import Any

from .model import packed_layout, packed_views  # noqa: F401
from .proto import ResetCmd

SEED_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"  # SeedHelper._characters (no I, no O)
SEED_LEN = 12
_SEED_INDEX = {c: i for i, c in enumerate(SEED_ALPHABET)}


def canonical_seed(seed: str) -> str:
    """``SeedHelper.CanonicalizeSeed``: upper case, O -> 0, I -> 1, trimmed."""
    return seed.upper().replace("O", "0").replace("I", "1").strip()


def random_seed(rng: Any = None) -> str:
    """A 12-character game seed; ``rng=None`` draws from the OS CSPRNG."""
    if rng is None:
        return "".join(secrets.choice(SEED_ALPHABET) for _ in range(SEED_LEN))
    return "".join(SEED_ALPHABET[i] for i in rng.integers(0, len(SEED_ALPHABET), SEED_LEN))


def seed_to_wire(seed: str) -> int:
    """RESET seed word: the canonical 12-character seed read as a base-34 number (< 2**62)."""
    s = canonical_seed(seed)
    if len(s) != SEED_LEN or any(c not in _SEED_INDEX for c in s):
        raise ValueError(f"not a {SEED_LEN}-character game seed: {seed!r}")
    x = 0
    for c in s:
        x = x * len(SEED_ALPHABET) + _SEED_INDEX[c]
    return x


def wire_to_seed(x: int) -> str:
    """Inverse of :func:`seed_to_wire`."""
    if not 0 <= x < len(SEED_ALPHABET) ** SEED_LEN:
        raise ValueError(f"wire seed out of range: {x}")
    out = []
    for _ in range(SEED_LEN):
        x, r = divmod(x, len(SEED_ALPHABET))
        out.append(SEED_ALPHABET[r])
    return "".join(reversed(out))


@dataclass(frozen=True)
class EpisodeJob:
    """One episode to play: lineup (character vocab id per seat), ascension and seed."""

    characters: tuple[int, ...]
    lineup: str
    ascension: int = 0
    seed: str | None = None
    seed_id: str = ""

    def __post_init__(self) -> None:
        parts = [p.strip().upper() for p in self.lineup.split("+") if p.strip()]
        assert self.lineup == "+".join(sorted(parts)), "EpisodeJob needs canonical seat order"
        assert len(self.characters) == len(parts)

    def reset_cmd(self, flags: int, max_decisions: int = 0) -> ResetCmd:
        """RESET with a per-seat cap: ``max_decisions * n_seats`` (0 = host default)."""
        assert max_decisions >= 0
        return ResetCmd(
            seed=0 if self.seed is None else seed_to_wire(self.seed),
            characters=self.characters,
            ascension=self.ascension,
            flags=flags,
            max_decisions=max_decisions * len(self.characters) if max_decisions else 0,
        )
