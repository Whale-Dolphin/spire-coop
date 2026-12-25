"""Batched Global B2 evaluation. Each active episode owns a host and its menu history."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from spire.actor import canonical_seed, seed_to_wire, wire_to_seed  # noqa: E402
from spire.host import HostConfig, HostProcess  # noqa: E402
from spire.schema import ActionCol, G, Kind  # noqa: E402
from spire.vocab import Catalog  # noqa: E402

from spire_coop.config import default_host_cmd, default_vocab_path
from spire_coop.evaluation.mp_batched import (  # noqa: E402
    _load_mp_only_card_ids,
    _SlotEpisodeState,
    build_mp_coop_catalog,
    summarize_records,
)
from spire_coop.evaluation.panels_n1000 import lineup_from_seed  # noqa: E402
from spire_coop.evaluation.team_metrics import (  # noqa: E402
    EnemyIdTracker,
    FightTracker,
    TeamVulnTracker,
    extract_vuln_view,
    load_card_target_types,
)
from spire_coop.models.global_policy import GlobalPolicy  # noqa: E402
from spire_coop.multiplayer.distill.env_pool import (  # noqa: E402
    load_all_excluded_mp_seeds,
    sample_safe_mp_train_seed,
)
from spire_coop.multiplayer.env.joint_env import JointCombatDriver  # noqa: E402
from spire_coop.multiplayer.env.mp_env import (  # noqa: E402
    DEFAULT_MP_RESET_FLAGS,
    HelperAiConfig,
    MpEnvConfig,
    MultiplayerEnv,
)
from spire_coop.multiplayer.global_data import PANEL_DIRS, RESERVED_3M_BAND

EVAL_SEED_RNG = 20261211 + 5000  # disjoint from the B1 equivalence (+1000*n) and stub (+777) streams
RESERVED_3M = (3_000_000, 3_010_000)


def make_seeds(n: int, n_seats: int, seed_file: Path | None) -> list[dict]:
    excluded = load_all_excluded_mp_seeds(list(PANEL_DIRS))
    if seed_file is not None:
        raw = json.loads(seed_file.read_text())
        eps = (
            raw["episodes"] if isinstance(raw, dict) else raw
        )  # panel JSON ({"episodes": [...]}) or a plain list
        if isinstance(raw, dict) and int(raw.get("n_seats", n_seats)) != n_seats:
            raise ValueError(f"panel {seed_file} is for {raw.get('n_seats')} seats, not {n_seats}")
        out = []
        for i, e in enumerate(eps[:n]):
            w = int(e["wire_int"]) if "wire_int" in e else int(seed_to_wire(canonical_seed(str(e["seed"]))))
            if RESERVED_3M_BAND[0] <= w < RESERVED_3M_BAND[1]:
                raise ValueError(f"seed {w} is in the reserved 3,000,000 band")
            out.append(
                {
                    "idx": i,
                    "wire_int": w,
                    "seed": str(wire_to_seed(w)),
                    "lineup": list(e.get("lineup") or lineup_from_seed(w, n_seats)),
                }
            )
        return out
    rng = np.random.default_rng(EVAL_SEED_RNG + 1000 * n_seats)
    out: list[dict] = []
    while len(out) < n:
        w = sample_safe_mp_train_seed(rng, excluded)
        if RESERVED_3M[0] <= w < RESERVED_3M[1] or any(e["wire_int"] == w for e in out):
            continue
        out.append(
            {
                "idx": len(out),
                "wire_int": w,
                "seed": str(wire_to_seed(w)),
                "lineup": list(lineup_from_seed(w, n_seats)),
            }
        )
    return out


def lineup_group(lineup: list[str]) -> str:
    """FOOL if any seat is FOOL, else NECRO if any seat is NECROBINDER, else other."""
    if "FOOL" in lineup:
        return "FOOL"
    if "NECROBINDER" in lineup:
        return "NECRO"
    return "other"


def play(
    arm: str,
    ep: dict,
    n_seats: int,
    agent: GlobalPolicy,
    driver: JointCombatDriver,
    ctx: dict,
    comm: bool,
    max_steps: int,
):
    spec = {
        "idx": ep["idx"],
        "n_seats": n_seats,
        "seed": ep["seed"],
        "wire_int": ep["wire_int"],
        "lineup": ep["lineup"],
    }
    st = _SlotEpisodeState(
        spec,
        ascension=10,
        comm_enabled=comm,
        enable_wait=False,
        partner_mode="self",
        policy_meta=ctx["policy_meta"][arm],
        use_cycle_ban=False,
        vocab=ctx["vocab"],
        mp_only_card_ids=ctx["mp_ids"],
        mend_key_id=ctx["mend"],
        coop_cat=ctx["coop_cat"],
    )
    obs, term = driver.reset(
        seed=int(ep["wire_int"]), characters=ep["lineup"], ascension=10, comm_enabled=comm
    )
    agent.begin_episode(n_seats)
    tc = {"steps": 0, "multi_cand_steps": 0, "nondefault_steps": 0, "p_default_sum": 0.0}
    vuln = TeamVulnTracker(keep_audit=ctx.get("audit_f") is not None)
    enemy_ids = EnemyIdTracker()
    fights = FightTracker(room_names=ctx.get("room_names"))
    while obs is not None and not (max_steps and tc["steps"] >= max_steps):
        free = bool(obs.raw_frame.gvals[int(G.IN_COMBAT)]) and int(obs.raw_frame.kind) == int(Kind.COMBAT)
        frame = agent.encode(obs.raw_frame, None if free else obs.seat)
        joint = yield frame
        host = int(joint.argmax())
        if not frame.legal[host]:
            raise RuntimeError("Global policy selected illegal action")
        if not free and agent.menu_bans[obs.seat].observed is not None:
            agent.menu_bans[obs.seat].record(obs.raw_frame, host)
        seat = int(obs.raw_frame.actions[host, int(ActionCol.SEAT)])
        chosen_obs = driver.global_observation(seat)
        probs = None
        local_action = chosen_obs.legal_host_actions.index(host)
        if chosen_obs.kind == int(Kind.COMBAT):
            probs = joint[list(chosen_obs.legal_host_actions)]
            probs = probs / probs.sum()
        multi = (
            len(driver.env._active_combat_seats(obs.raw_frame)) > 1 if driver.is_joint_decision() else False
        )
        default_p = float(joint[list(obs.legal_host_actions)].sum())
        st.record_pre_action_obs(chosen_obs)
        env_act = st.record_chosen_action(chosen_obs, local_action, probs)
        host_a = int(chosen_obs.legal_host_actions[env_act])
        vuln.update(
            extract_vuln_view(chosen_obs.raw_frame, host_a, ctx["coop_cat"], ctx["target_types"], enemy_ids)
        )
        fights.update(chosen_obs.raw_frame, host_a)
        if multi:
            tc["multi_cand_steps"] += 1
            tc["nondefault_steps"] += int(chosen_obs.seat != obs.seat)
            tc["p_default_sum"] += default_p
        obs, done, info = driver.env.step(env_act)
        st.record_post_step(obs, done, info.terminal)
        tc["steps"] += 1
    term = driver.env.terminal_info
    tc.update(vuln.finish())
    tc.update(fights.finish())
    if ctx.get("audit_f") is not None:
        for a in vuln.audit:
            ctx["audit_f"].write(json.dumps({"arm": arm, "idx": ep["idx"], **a}) + "\n")
    pair_key = {
        "wire_int": int(ep["wire_int"]),
        "lineup": list(ep["lineup"]),
        "n_seats": n_seats,
        "ascension": 10,
        "comm": bool(comm),
        "panel": ctx.get("panel"),
    }
    if term is None:  # stopped by --max-steps (smoke only)
        return {
            "arm": arm,
            **spec,
            "outcome": "stopped",
            "group": lineup_group(ep["lineup"]),
            "pair_key": pair_key,
            **tc,
        }
    rec = st.build_record(term)
    rec.update(
        {"arm": arm, "lineup": ep["lineup"], "group": lineup_group(ep["lineup"]), "pair_key": pair_key, **tc}
    )
    return rec


def evaluate_batch(policy, episodes):
    return sorted(_roll(policy, episodes, lambda slot: None), key=lambda record: record["idx"])


@torch.inference_mode()
def _advance(item):
    slot, episode, reply = item
    try:
        frame = episode.send(reply)
    except StopIteration as result:
        return slot, None, result.value
    return slot, episode, frame


def _roll(policy, episodes, refill, pool=None, width=None):
    pending = [(slot, ep, None) for slot, ep in enumerate(episodes)]
    dispatch = map if pool is None else pool.map
    width = width or len(pending) or 1
    # ThreadPoolExecutor.map submits eagerly. Keep both groups in flight so the
    # simulator can process the next group while the current one is on device.
    groups = deque(dispatch(_advance, pending[i : i + width]) for i in range(0, len(pending), width))
    while groups:
        active = []
        frames = []
        # The next action for each host depends on its own previous reply.
        # Ordered map preserves the policy batch order despite variable host latency.
        for slot, episode, frame in groups.popleft():
            while episode is None:
                yield frame
                episode = refill(slot)
                if episode is None:
                    break
                slot, episode, frame = _advance((slot, episode, None))
            if episode is not None:
                frames.append(frame)
                active.append((slot, episode))
        if not active:
            continue
        with torch.inference_mode():
            rows = policy.rank(frames)
            pending = [
                (slot, ep, np.exp(row[: frame.sample.n_actions]))
                for (slot, ep), row, frame in zip(active, rows, frames, strict=True)
            ]
        groups.append(dispatch(_advance, pending))


def _resume(path, seeds, fingerprint):
    prior = {}
    if (path / "panel.sha256").read_text().strip() != fingerprint:
        raise ValueError("checkpoint or evaluation panel differs from prior run")
    for file in sorted(path.glob("lane-*.jsonl")):
        with file.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break  # an interrupted write is not a completed game
                row = json.loads(line)
                i = row["idx"]
                if (
                    type(i) is not int
                    or not 0 <= i < len(seeds)
                    or i in prior
                    or row["arm"] != "global"
                    or row["seed"] != seeds[i]["seed"]
                    or row["wire_int"] != seeds[i]["wire_int"]
                    or row["lineup"] != seeds[i]["lineup"]
                ):
                    raise ValueError("invalid or duplicate evaluation record")
                if row["outcome"] in ("win", "loss"):
                    prior[i] = row
    return prior


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--host-cmd", default=default_host_cmd())
    parser.add_argument("--seats", type=int, choices=range(1, 5), required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed-file", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--bf16", action="store_true", help="use bfloat16 autocast for inference")
    parser.add_argument("--processes", type=int, default=1, help="independent policy processes per device")
    parser.add_argument(
        "--host-threads", type=int, default=1, help="concurrent host steps per process with --refill"
    )
    parser.add_argument("--refill", action="store_true", help="start another game when a slot finishes")
    parser.add_argument("--pipeline", action="store_true", help="overlap two batches of hosts per process")
    parser.add_argument("--resume-from", type=Path, help="read completed games from a prior output directory")
    args = parser.parse_args(argv)
    if min(args.games, args.batch_size, args.processes) < 1:
        parser.error("games, processes and batch size must be positive")
    if args.pipeline:
        args.refill = True
    if args.host_threads < 1 or (args.host_threads > 1 and not args.refill):
        parser.error("host threads must be positive and multiple threads require --refill")
    seeds = make_seeds(args.games, args.seats, args.seed_file)
    args.parallel = args.processes > 1 or args.refill or args.resume_from is not None
    if not args.parallel:
        records = _run_lane(args, 0, seeds)
        summary = summarize_records(records, "global")
        (args.out_dir / f"summary_s{args.seats}.json").write_text(json.dumps(summary, indent=2))
        return
    if len(seeds) != args.games or len({s["wire_int"] for s in seeds}) != len(seeds):
        parser.error("expected exactly --games distinct panel seeds")
    start = time.monotonic()
    with args.ckpt.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    digest.update(
        json.dumps([args.seats, args.packed, args.device, args.host_cmd, seeds], sort_keys=True).encode()
    )
    if args.bf16:
        digest.update(b"bf16")
    fingerprint = digest.hexdigest()
    prior = _resume(args.resume_from, seeds, fingerprint) if args.resume_from else {}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    games = args.out_dir / f"games_s{args.seats}.jsonl"
    if games.exists() or any(args.out_dir.glob("lane-*.jsonl")):
        parser.error("use a fresh output directory")
    with (args.out_dir / "panel.sha256").open("x") as out:
        print(fingerprint, file=out)
    records = list(prior.values())
    if prior:
        with (args.out_dir / "lane-prior.jsonl").open("x") as out:
            for record in records:
                print(json.dumps(record), file=out)
    todo = [ep for ep in seeds if ep["idx"] not in prior]
    count = min(args.processes, len(todo))
    if count == 1:
        records.extend(_run_lane(args, 0, todo))
    elif count:
        with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_run_lane, args, i, todo[i::count]) for i in range(count)]
            for future in futures:
                records.extend(future.result())
    records.sort(key=lambda r: r["idx"])
    if [r["idx"] for r in records] != list(range(args.games)):
        raise ValueError("incomplete evaluation")
    with games.open("x") as out:
        for record in records:
            print(json.dumps(record), file=out)
    summary = summarize_records(records, "global")
    wall = time.monotonic() - start
    valid = sum(r["outcome"] in ("win", "loss") for r in records) - len(prior)
    summary.update(wall_s=wall, resumed=len(prior), new_valid_per_minute=60 * valid / wall)
    (args.out_dir / f"summary_s{args.seats}.json").write_text(json.dumps(summary, indent=2))


def _run_lane(args, lane, seeds):
    if args.processes > 1:
        torch.set_num_threads(1)
    policy = GlobalPolicy(args.device, args.ckpt, bf16=args.bf16, use_packed=args.packed)
    vocab = policy.vocab
    vdir = default_vocab_path().parent
    catalog = Catalog.load(vdir / "catalog.json", vocab)
    meta = dict(
        policy_name="global_b2",
        student_ckpt=str(args.ckpt),
        partner_ckpt=None,
        ckpt_format="team_global_b2/1",
        ckpt_stage="global_b2",
        seat_cond_mode="global",
        compat_vocab=False,
        game_version=str(vocab.game_version),
    )
    ctx = dict(
        vocab=vocab,
        mp_ids=_load_mp_only_card_ids(vdir),
        mend=int(vocab["rest_option"].index.get("MEND", -1)),
        coop_cat=build_mp_coop_catalog(vocab, catalog),
        policy_meta={"global": meta},
        target_types=load_card_target_types(vdir / "catalog.json"),
        panel=str(args.seed_file or "train_stream"),
        room_names=vocab["enum:RoomType"].entries if "enum:RoomType" in vocab else None,
    )
    cfg = MpEnvConfig(
        enable_wait=False,
        comm_enabled=True,
        reset_flags=DEFAULT_MP_RESET_FLAGS,
        helper=HelperAiConfig(enabled=False),
        build_ego_frame=False,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hosts = []
    records = []
    try:
        drivers = []
        slots = args.batch_size * (2 if args.pipeline else 1)
        for slot in range(min(slots, len(seeds))):
            host = HostProcess(
                HostConfig(
                    command=(args.host_cmd,),
                    name=f"global_{lane}_{slot}",
                    reset_timeout=60,
                    step_timeout=30,
                    start_timeout=120,
                    expected_hashes=(int(vocab.hash), int(catalog.hash)),
                    log_path=str(args.out_dir / f"host_{lane}_{slot}.log"),
                )
            )
            hosts.append(host)
            drivers.append(JointCombatDriver(MultiplayerEnv(host, vocab, cfg, rng_seed=EVAL_SEED_RNG)))
        remaining = iter(seeds)

        def refill(slot):
            ep = next(remaining, None)
            if ep is not None:
                return play("global", ep, args.seats, copy.copy(policy), drivers[slot], ctx, True, 0)

        filename = f"lane-{lane}.jsonl" if args.parallel else f"games_s{args.seats}.jsonl"
        threads = min(len(drivers), args.host_threads)
        with (
            (args.out_dir / filename).open("x") as out,
            ThreadPoolExecutor(threads) if threads > 1 or args.pipeline else nullcontext() as pool,
        ):
            while len(records) < len(seeds):
                width = min(len(drivers), len(seeds) - len(records))
                episodes = [refill(j) for j in range(width)]
                batch = (
                    _roll(policy, episodes, refill, pool, args.batch_size)
                    if args.refill
                    else evaluate_batch(policy, episodes)
                )
                for record in batch:
                    records.append(record)
                    print(json.dumps(record), file=out, flush=True)
    finally:
        for host in hosts:
            host.close()
    return records


if __name__ == "__main__":
    main()
