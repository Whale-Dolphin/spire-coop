#!/usr/bin/env python3
"""Generate and verify frozen 1000-episode multiplayer evaluation panels (`mp_eval_s{1,2,3,4}_n1000.json`).

Hard guarantees:
  - Seeds are drawn strictly from `[2^60, 2^61)` (`[1152921504606846976, 2305843009213693952)`)
    using pure deterministic `splitmix64` (platform- and NumPy-version-independent).
  - Strictly disjoint from:
      1. Existing `mp_zeroshot_s{1,2,3,4}_n200.json` panels (`800` seeds),
      2. All single-player eval panels (`*-blind1000.json`, `*-dev1000.json`, `*-dread1000.json`,
         `GATE_*.json`, `picks_6x1000_panel.json`, etc.),
      3. Reserved `3,000,000` band (`[3_000_000, 3_010_000)`),
      4. Each other across `s1, s2, s3, s4` (all 4,000 seeds globally unique).
  - Lineups match `eval_mp_zeroshot.lineup_from_seed(wire_int, n_seats)` exactly.
  - Exact bijection `seed_to_wire(wire_to_seed(x)) == x` verified on every episode.

Usage:
  # Generate (refuses to overwrite existing frozen panels unless --force):
  python make_mp_eval_panels_n1000.py --generate

  # Verify existing panels:
  python make_mp_eval_panels_n1000.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from spire_coop.config import default_coop_panels_dir, default_spirenet_panels_dir

CHARS: tuple[str, ...] = (
    "IRONCLAD",
    "SILENT",
    "DEFECT",
    "NECROBINDER",
    "REGENT",
    "FOOL",
)

BAND_LO: int = 1 << 60  # 1,152,921,504,606,846,976
BAND_HI: int = 1 << 61  # 2,305,843,009,213,693,952
MAX_SEED_WIRE_INT: int = 34**12  # 2,386,420,683,693,101,056
RESERVED_3M_LO: int = 3_000_000
RESERVED_3M_HI: int = 3_010_000
DEFAULT_RNG_SEED: int = 20261210
DEFAULT_N_EPISODES: int = 1000
DEFAULT_SEATS: tuple[int, ...] = (1, 2, 3, 4)

_MASK64: int = 0xFFFFFFFFFFFFFFFF
_MASK60: int = (1 << 60) - 1


def splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def lineup_from_seed(wire_int: int, n_seats: int) -> tuple[str, ...]:
    """Deterministically draw `n_seats` characters WITH replacement from CHARS (matches `eval_mp_zeroshot`)."""
    if n_seats not in (1, 2, 3, 4):
        raise ValueError(f"unsupported n_seats={n_seats}")
    state = (int(wire_int) ^ (int(n_seats) * 0x9E3779B97F4A7C15)) & _MASK64
    out: list[str] = []
    for k in range(n_seats):
        state = splitmix64(state + k + 1)
        out.append(CHARS[state % len(CHARS)])
    return tuple(out)


def _wire_to_seed_compat(x: int) -> str:
    from spire.actor import wire_to_seed

    return str(wire_to_seed(int(x)))


def _seed_to_wire_compat(s: str) -> int:
    from spire.actor import seed_to_wire

    return int(seed_to_wire(str(s)))


def _canonical_seed_compat(s: str) -> str:
    from spire.actor import canonical_seed

    return str(canonical_seed(str(s)))


def default_exclude_dirs() -> tuple[Path, ...]:
    return (
        default_spirenet_panels_dir(),
        default_coop_panels_dir(),
    )


def collect_excluded_seeds(
    dirs: Sequence[Path],
    *,
    ignore_filenames: frozenset[str] = frozenset(),
) -> tuple[set[str], set[int], list[str]]:
    """Collect all seeds from existing panel JSON files, optionally skipping target panel filenames."""
    excl_strs: set[str] = set()
    excl_ints: set[int] = set()
    sources: list[str] = []
    seen_paths: set[Path] = set()

    for pdir in dirs:
        if not pdir.is_dir():
            continue
        for p in sorted(pdir.glob("*.json")):
            rp = p.resolve()
            if rp in seen_paths or p.name in ignore_filenames:
                continue
            seen_paths.add(rp)
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            found: list[Any] = []
            if isinstance(d.get("seeds"), list):
                found.extend(d["seeds"])
            if isinstance(d.get("seeds_by_char"), dict):
                for lst in d["seeds_by_char"].values():
                    if isinstance(lst, list):
                        found.extend(lst)
            if isinstance(d.get("episodes"), list):
                for ep in d["episodes"]:
                    if isinstance(ep, dict):
                        if "seed" in ep:
                            found.append(ep["seed"])
                        if "wire_int" in ep:
                            excl_ints.add(int(ep["wire_int"]))
            if found:
                sources.append(f"{p.name}({len(found)})")
                for s in found:
                    if isinstance(s, str):
                        cs = _canonical_seed_compat(s)
                        excl_strs.add(cs)
                        excl_ints.add(_seed_to_wire_compat(cs))
                    elif isinstance(s, int):
                        excl_ints.add(int(s))
                        if 0 <= int(s) < MAX_SEED_WIRE_INT:
                            excl_strs.add(_wire_to_seed_compat(int(s)))
    return excl_strs, excl_ints, sources


def _panel_filename(n_seats: int, n_episodes: int) -> str:
    return f"mp_eval_s{int(n_seats)}_n{int(n_episodes)}.json"


def generate_panels(
    out_dir: Path,
    *,
    seats: Sequence[int] = DEFAULT_SEATS,
    n_episodes: int = DEFAULT_N_EPISODES,
    ascension: int = 10,
    rng_seed: int = DEFAULT_RNG_SEED,
    exclude_dirs: Sequence[Path] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Generate deterministic `splitmix64` `[2^60, 2^61)` frozen panels for `seats`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target_names = frozenset(_panel_filename(ns, n_episodes) for ns in seats)
    excl_dirs = tuple(exclude_dirs) if exclude_dirs is not None else default_exclude_dirs()
    excl_strs, excl_ints, excl_sources = collect_excluded_seeds(excl_dirs, ignore_filenames=target_names)

    used_strs: set[str] = set()
    used_ints: set[int] = set()
    state = splitmix64(int(rng_seed) ^ 0x517CC1B727220A95)

    created: dict[str, Any] = {}
    for ns in seats:
        ns_i = int(ns)
        out_path = out_dir / _panel_filename(ns_i, n_episodes)
        if out_path.is_file() and not force:
            d_existing = json.loads(out_path.read_text(encoding="utf-8"))
            for ep in d_existing.get("episodes", ()):
                used_strs.add(str(ep["seed"]))
                used_ints.add(int(ep["wire_int"]))
            created[f"s{ns_i}"] = {
                "path": str(out_path),
                "status": "kept_existing",
                "n_episodes": len(d_existing.get("episodes", ())),
            }
            continue

        episodes: list[dict[str, Any]] = []
        panel_ints: list[int] = []
        state = splitmix64(state ^ (ns_i * 0xD1B54A32D192ED03))

        while len(episodes) < int(n_episodes):
            state = splitmix64(state)
            x = BAND_LO + (state & _MASK60)
            if not (BAND_LO <= x < BAND_HI):
                continue
            if RESERVED_3M_LO <= x < RESERVED_3M_HI:
                continue
            if x in excl_ints or x in used_ints:
                continue
            s = _wire_to_seed_compat(x)
            if s in excl_strs or s in used_strs:
                continue
            if _seed_to_wire_compat(s) != x:
                raise AssertionError(f"Bijection failure for wire_int={x} -> seed={s}")
            used_ints.add(x)
            used_strs.add(s)
            panel_ints.append(x)
            lu = list(lineup_from_seed(x, ns_i))
            episodes.append(
                {
                    "idx": len(episodes),
                    "seed": s,
                    "wire_int": x,
                    "n_seats": ns_i,
                    "lineup": lu,
                }
            )

        char_counts = {c: 0 for c in CHARS}
        for ep in episodes:
            for c in ep["lineup"]:
                char_counts[c] += 1

        payload: dict[str, Any] = {
            "name": f"mp_eval_s{ns_i}_n{int(n_episodes)}_v1",
            "n_seats": ns_i,
            "ascension": int(ascension),
            "n_episodes": int(n_episodes),
            "rng_seed": int(rng_seed),
            "seed_generator": "pure_splitmix64",
            "wire_int_band": [BAND_LO, BAND_HI],
            "lineup_rule": "splitmix64(wire_int ^ (n_seats * 0x9E3779B97F4A7C15)), with replacement from 6 CHARS",
            "char_seat_counts": char_counts,
            "disjointness_proof": {
                "band_lo": BAND_LO,
                "band_hi": BAND_HI,
                "max_seed_wire_int_34pow12": MAX_SEED_WIRE_INT,
                "panel_min_wire_int": min(panel_ints),
                "panel_max_wire_int": max(panel_ints),
                "strictly_in_2pow60_2pow61": bool(min(panel_ints) >= BAND_LO and max(panel_ints) < BAND_HI),
                "strictly_below_34pow12": bool(max(panel_ints) < MAX_SEED_WIRE_INT),
                "reserved_3m_overlap": sum(1 for x in panel_ints if RESERVED_3M_LO <= x < RESERVED_3M_HI),
                "excluded_panel_files": excl_sources,
                "excluded_unique_seeds": len(excl_ints),
                "overlap_with_excluded": 0,
            },
            "episodes": episodes,
        }
        txt = json.dumps(payload, indent=2) + "\n"
        out_path.write_text(txt, encoding="utf-8")
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        md5 = hashlib.md5(txt.encode("utf-8")).hexdigest()
        created[f"s{ns_i}"] = {
            "path": str(out_path),
            "status": "generated",
            "n_episodes": len(episodes),
            "min_wire_int": min(panel_ints),
            "max_wire_int": max(panel_ints),
            "char_seat_counts": char_counts,
            "md5": md5,
            "sha256_12": sha[:12],
        }

    return {
        "ok": True,
        "out_dir": str(out_dir),
        "excluded_sources_count": len(excl_sources),
        "excluded_unique_seeds": len(excl_ints),
        "panels": created,
    }


def verify_panels(
    panel_dir: Path,
    *,
    seats: Sequence[int] = DEFAULT_SEATS,
    n_episodes: int = DEFAULT_N_EPISODES,
    exclude_dirs: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Strictly verify frozen `mp_eval_s{N}_n1000.json` panels for band, bijection, lineup, and disjointness."""
    target_names = frozenset(_panel_filename(ns, n_episodes) for ns in seats)
    excl_dirs = tuple(exclude_dirs) if exclude_dirs is not None else default_exclude_dirs()
    excl_strs, excl_ints, excl_sources = collect_excluded_seeds(excl_dirs, ignore_filenames=target_names)

    global_ints: set[int] = set()
    global_strs: set[str] = set()
    per_seat: dict[str, Any] = {}
    errors: list[str] = []

    for ns in seats:
        ns_i = int(ns)
        p = panel_dir / _panel_filename(ns_i, n_episodes)
        if not p.is_file():
            errors.append(f"Missing panel file: {p}")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        eps = d.get("episodes", [])
        if int(d.get("n_seats", -1)) != ns_i:
            errors.append(f"{p.name}: n_seats={d.get('n_seats')} != {ns_i}")
        if len(eps) != int(n_episodes):
            errors.append(f"{p.name}: len(episodes)={len(eps)} != {n_episodes}")

        local_ints: set[int] = set()
        overlap_excl = 0
        overlap_cross = 0
        bad_band = 0
        bad_3m = 0
        bad_bijection = 0
        bad_lineup = 0

        for idx, ep in enumerate(eps):
            x = int(ep["wire_int"])
            s = str(ep["seed"])
            if int(ep.get("idx", -1)) != idx or int(ep.get("n_seats", -1)) != ns_i:
                errors.append(f"{p.name}[{idx}]: bad idx/n_seats metadata")
            if not (BAND_LO <= x < BAND_HI):
                bad_band += 1
            if RESERVED_3M_LO <= x < RESERVED_3M_HI:
                bad_3m += 1
            if _wire_to_seed_compat(x) != s or _seed_to_wire_compat(s) != x:
                bad_bijection += 1
            if list(ep.get("lineup", [])) != list(lineup_from_seed(x, ns_i)):
                bad_lineup += 1
            if x in excl_ints or s in excl_strs:
                overlap_excl += 1
            if x in global_ints or s in global_strs:
                overlap_cross += 1
            local_ints.add(x)
            global_ints.add(x)
            global_strs.add(s)

        dups_within = len(eps) - len(local_ints)
        if any((dups_within, overlap_excl, overlap_cross, bad_band, bad_3m, bad_bijection, bad_lineup)):
            errors.append(
                f"{p.name}: dups={dups_within} excl={overlap_excl} cross={overlap_cross} "
                f"band={bad_band} 3m={bad_3m} bij={bad_bijection} lineup={bad_lineup}"
            )
        per_seat[f"s{ns_i}"] = {
            "path": str(p),
            "n_episodes": len(eps),
            "unique_seeds": len(local_ints),
            "min_wire_int": min(local_ints) if local_ints else None,
            "max_wire_int": max(local_ints) if local_ints else None,
            "overlap_with_excluded": overlap_excl,
            "overlap_across_seats": overlap_cross,
            "md5": hashlib.md5(p.read_bytes()).hexdigest(),
        }

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "total_unique_seeds": len(global_ints),
        "excluded_sources_checked": len(excl_sources),
        "excluded_unique_seeds": len(excl_ints),
        "panels": per_seat,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Generate & verify frozen n=1000 multiplayer eval panels ([2^60, 2^61))")
    ap.add_argument("--generate", action="store_true", help="Generate mp_eval_s{1..4}_n1000.json")
    ap.add_argument("--verify", action="store_true", help="Verify mp_eval_s{1..4}_n1000.json disjointness & invariants")
    ap.add_argument("--out-dir", type=Path, default=default_coop_panels_dir())
    ap.add_argument("--seats", type=int, nargs="+", default=[1, 2, 3, 4], choices=(1, 2, 3, 4))
    ap.add_argument("--n-episodes", type=int, default=DEFAULT_N_EPISODES)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--rng-seed", type=int, default=DEFAULT_RNG_SEED)
    ap.add_argument("--exclude-dir", type=Path, action="append", default=None)
    ap.add_argument("--force", action="store_true", help="Overwrite existing panel files")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.generate and not args.verify:
        args.verify = True
    excl = tuple(args.exclude_dir) if args.exclude_dir else None
    if args.generate:
        gen_rep = generate_panels(
            args.out_dir,
            seats=args.seats,
            n_episodes=int(args.n_episodes),
            ascension=int(args.ascension),
            rng_seed=int(args.rng_seed),
            exclude_dirs=excl,
            force=bool(args.force),
        )
        print(json.dumps({"generate": gen_rep}, indent=2), flush=True)
    if args.verify or args.generate:
        ver_rep = verify_panels(
            args.out_dir,
            seats=args.seats,
            n_episodes=int(args.n_episodes),
            exclude_dirs=excl,
        )
        print(json.dumps({"verify": ver_rep}, indent=2), flush=True)
        return 0 if ver_rep["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
