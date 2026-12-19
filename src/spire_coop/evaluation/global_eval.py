"""Batched Global B2 evaluation. Each active episode owns a host and its menu history."""

from __future__ import annotations

import argparse
import copy
import json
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


@torch.inference_mode()
def evaluate_batch(policy, episodes):
    pending = [(episode, None) for episode in episodes]
    records = []
    while pending:
        active = []
        frames = []
        for episode, reply in pending:
            try:
                frames.append(episode.send(reply))
                active.append(episode)
            except StopIteration as result:
                records.append(result.value)
        if not active:
            break
        rows = policy.rank(frames)
        pending = [
            (ep, np.exp(row[: frame.sample.n_actions]))
            for ep, row, frame in zip(active, rows, frames, strict=True)
        ]
    return sorted(records, key=lambda record: record["idx"])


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
    args = parser.parse_args(argv)
    if min(args.games, args.batch_size) < 1:
        parser.error("games and batch size must be positive")
    seeds = make_seeds(args.games, args.seats, args.seed_file)
    policy = GlobalPolicy(args.device, args.ckpt, use_packed=args.packed)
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
        for slot in range(min(args.batch_size, len(seeds))):
            host = HostProcess(
                HostConfig(
                    command=(args.host_cmd,),
                    name=f"global_{slot}",
                    reset_timeout=60,
                    step_timeout=30,
                    start_timeout=120,
                    expected_hashes=(int(vocab.hash), int(catalog.hash)),
                    log_path=str(args.out_dir / f"host_{slot}.log"),
                )
            )
            hosts.append(host)
            drivers.append(JointCombatDriver(MultiplayerEnv(host, vocab, cfg, rng_seed=EVAL_SEED_RNG)))
        with (args.out_dir / f"games_s{args.seats}.jsonl").open("x") as out:
            for i in range(0, len(seeds), args.batch_size):
                episodes = [
                    play("global", ep, args.seats, copy.copy(policy), drivers[j], ctx, True, 0)
                    for j, ep in enumerate(seeds[i : i + args.batch_size])
                ]
                for record in evaluate_batch(policy, episodes):
                    records.append(record)
                    print(json.dumps(record), file=out, flush=True)
    finally:
        for host in hosts:
            host.close()
    summary = summarize_records(records, "global")
    (args.out_dir / f"summary_s{args.seats}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
