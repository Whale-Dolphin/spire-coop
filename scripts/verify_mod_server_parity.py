#!/usr/bin/env python3
"""Independent two-path E2E parity verifier for the STS2 multiplayer mod inference server.

Compares two completely independent inference paths on live SpireHost multiplayer runs:
  - Path A (Reference): `eval_mp_batched.BatchedStudentPolicy` loaded directly from the
    checkpoint, driving real `SpireHost` episodes via `MultiplayerEnv` (greedy, enable_wait=False).
  - Path B (Mod Server): A separate `MultiplayerInferenceServer` (`spire_coop.mod_bridge.server`)
    on loopback `127.0.0.1` TCP backed by an independently loaded `CoopPolicyBackend.from_checkpoint`.
    At every decision point, Path B receives ONLY the raw SPOB bytes filtered to `acting_seat`
    (`filter_spob_actions_for_seat`) + Protocol v1 `teammate_comm` JSON over the TCP socket.

Every step advances SpireHost with Path A's action; Path B is purely observed and compared.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shlex
import socket
import struct
import sys
import threading
import time
from typing import Any

import numpy as np

from spire_coop.mod_bridge.backend import CoopPolicyBackend
from spire_coop.mod_bridge.comm_bridge import private_snapshots_to_wire_comm
from spire_coop.mod_bridge.perspective import filter_spob_actions_for_seat
from spire_coop.mod_bridge.protocol import (
    WireEnvelope,
    WireMessageType,
    decode_frame,
    encode_message,
)
from spire_coop.mod_bridge.server import HandshakeExpectation, MultiplayerInferenceServer


KIND_NAMES: dict[int, str] = {
    0: "NONE",
    1: "MAP",
    2: "COMBAT",
    3: "CARD_SELECT",
    4: "REWARD",
    5: "CARD_REWARD",
    6: "EVENT",
    7: "SHOP",
    8: "REST",
    9: "TREASURE",
    10: "CONFIRM",
    11: "BUNDLE",
    12: "CRYSTAL",
    13: "TERMINAL",
}


@dataclass
class MismatchRecord:
    episode_label: str
    step: int
    kind: str
    n_seats: int
    seat: int
    comm_on: bool
    n_actions: int
    host_act_a: int
    host_act_b: int
    top2_margin_a: float
    logit_a_chosen: float
    logit_a_other: float
    max_abs_logit_diff: float | None = None


@dataclass
class ParityReport:
    total_decisions: int = 0
    matched_decisions: int = 0
    by_kind: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    by_config: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    mend_decisions: int = 0
    mend_matched: int = 0
    comm_nonempty_decisions: int = 0
    comm_nonempty_matched: int = 0
    comm_off_decisions: int = 0
    comm_off_matched: int = 0
    max_abs_logit_diff: float = 0.0
    # Local seat (seat == 0) advisor path (mode="advisor") metrics
    advisor_seat0_decisions: int = 0
    advisor_seat0_top1_matched: int = 0
    advisor_seat0_max_prob_diff: float = 0.0
    advisor_seat0_max_logit_diff: float = 0.0
    advisor_idempotent_checked: int = 0
    advisor_idempotent_matched: int = 0
    advisor_mismatches: list[MismatchRecord] = field(default_factory=list)
    mismatches: list[MismatchRecord] = field(default_factory=list)
    episodes_summary: list[dict[str, Any]] = field(default_factory=list)

    @property
    def match_rate(self) -> float:
        return 100.0 * self.matched_decisions / self.total_decisions if self.total_decisions > 0 else 0.0


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _recv_envelope(sock: socket.socket) -> WireEnvelope:
    prefix = _recv_exact(sock, 4)
    (total_len,) = struct.unpack("<I", prefix)
    body = _recv_exact(sock, total_len)
    return decode_frame(prefix + body)


def _compute_top2_margin(logits: np.ndarray) -> float:
    finite = logits[np.isfinite(logits)]
    if finite.size <= 1:
        return float("inf")
    top2 = np.partition(finite, -2)[-2:]
    return float(max(top2) - min(top2))


def _has_mend_option(raw_frame: Any, mend_key_id: int) -> bool:
    from spire.schema import G, Kind, OptionCol, Table

    if mend_key_id < 0 or int(raw_frame.gvals[G.KIND]) != int(Kind.REST):
        return False
    opts = raw_frame.table(Table.OPTIONS)
    if opts is None or len(opts) == 0:
        return False
    return bool(np.any(opts[:, OptionCol.KEY_ID] == mend_key_id))


def run_two_path_parity(
    *,
    ckpt_path: Path,
    vocab_dir: Path,
    host_cmd: str,
    mopd_mp_dir: Path,
    episodes_2p: int = 4,
    episodes_4p: int = 4,
    max_host_steps: int = 1200,
    max_decisions_per_ep: int = 250,
    device: str = "cpu",
    use_bf16: bool = False,
    verify_advisor: bool = True,
) -> ParityReport:
    # Ensure mopd_sh/multiplayer and train/ are importable for Path A (`eval_mp_batched`).
    for extra in (mopd_mp_dir, mopd_mp_dir / "train", mopd_mp_dir.parent / "scripts"):
        s = str(extra)
        if extra.is_dir() and s not in sys.path:
            sys.path.insert(0, s)

    import eval_mp_batched as emb  # type: ignore[import-not-found]
    from mp_env import (  # type: ignore[import-not-found]
        DEFAULT_MP_RESET_FLAGS,
        HelperAiConfig,
        MpEnvConfig,
        MultiplayerEnv,
        strip_frame_trailers,
    )
    from mp_student import COMM_MODE_OFF, COMM_MODE_ON, COMM_MODE_SOLO  # type: ignore[import-not-found]
    from spire.cycle import CycleBan
    from spire.host import HostConfig, HostProcess
    from spire.schema import G
    from spire.vocab import Catalog, Vocab

    vocab = Vocab.load(vocab_dir / "vocab.json")
    catalog = Catalog.load(vocab_dir / "catalog.json", vocab)
    mend_key_id = int(vocab["rest_option"].index.get("MEND", -1)) if "rest_option" in vocab else -1

    # ---- Path A: Reference `eval_mp_batched.BatchedStudentPolicy` ----
    policy_a = emb.BatchedStudentPolicy(
        ckpt_path,
        vocab_dir,
        use_cycle_ban=True,
        comm_enabled=True,
        enable_wait=False,
        device=device,
        bf16=use_bf16,
        use_packed=True,
    )

    # ---- Path B: Independent TCP `MultiplayerInferenceServer` + `CoopPolicyBackend` ----
    backend_b = CoopPolicyBackend.from_checkpoint(
        ckpt_path,
        vocab_dir,
        device=device,
        temperature=0.0,
        enable_wait=False,
        comm_enabled=True,
        use_cycle_ban=True,
        top_k=5,
        use_bf16=use_bf16,
    )
    server = MultiplayerInferenceServer(
        backend_b,
        expectation=HandshakeExpectation(
            vocab_hash=int(vocab.hash),
            catalog_hash=int(catalog.hash),
        ),
        host="127.0.0.1",
        port=0,
    )
    loop = asyncio.new_event_loop()
    ready_evt = threading.Event()
    port_box: list[int] = []

    def _run_server_loop() -> None:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(server.start())
        port_box.append(server.bound_port)
        ready_evt.set()
        loop.run_forever()
        loop.run_until_complete(server.stop())
        loop.close()

    server_thread = threading.Thread(target=_run_server_loop, daemon=True)
    server_thread.start()
    if not ready_evt.wait(timeout=15.0) or not port_box:
        raise RuntimeError("Failed to start Path B MultiplayerInferenceServer")
    server_port = int(port_box[0])

    # Build episode schedule: alternate comm_on and comm_off across both 2-seat and 4-seat games.
    schedule: list[tuple[str, list[str], bool, int]] = []
    lineups_2p = [
        ["IRONCLAD", "SILENT"],
        ["DEFECT", "NECROBINDER"],
        ["IRONCLAD", "REGENT"],
        ["SILENT", "DEFECT"],
    ]
    lineups_4p = [
        ["IRONCLAD", "SILENT", "DEFECT", "REGENT"],
        ["SILENT", "NECROBINDER", "REGENT", "IRONCLAD"],
        ["DEFECT", "IRONCLAD", "SILENT", "NECROBINDER"],
        ["REGENT", "DEFECT", "NECROBINDER", "SILENT"],
    ]
    for i in range(episodes_2p):
        comm_on = (i % 2 == 0)
        schedule.append((f"2p_{'comm_on' if comm_on else 'comm_off'}_{i}", lineups_2p[i % len(lineups_2p)], comm_on, 20001 + i * 97))
    for i in range(episodes_4p):
        comm_on = (i % 2 == 0)
        schedule.append((f"4p_{'comm_on' if comm_on else 'comm_off'}_{i}", lineups_4p[i % len(lineups_4p)], comm_on, 40001 + i * 131))

    report = ParityReport()
    host_env = dict(os.environ)
    host_env["DOTNET_PROCESSOR_COUNT"] = "1"
    host_env["OMP_NUM_THREADS"] = "1"

    env_cfg = MpEnvConfig(
        enable_wait=False,
        comm_enabled=True,
        reset_flags=DEFAULT_MP_RESET_FLAGS,
        ask_every_seat=False,
        offer_undo_end_turn=False,
        max_host_steps=max_host_steps,
        helper=HelperAiConfig(enabled=False),
        build_ego_frame=True,
    )

    sock = socket.create_connection(("127.0.0.1", server_port), timeout=30.0)
    host_proc: HostProcess | None = None
    try:
        # Protocol v1 HELLO handshake
        sock.sendall(
            encode_message(
                WireMessageType.HELLO,
                {
                    "protocol_version": 1,
                    "schema_version": 1,
                    "vocab_hash": int(vocab.hash),
                    "catalog_hash": int(catalog.hash),
                    "client_role": "parity_verifier",
                },
            )
        )
        ack_env = _recv_envelope(sock)
        if ack_env.msg_type != WireMessageType.HELLO_ACK or not ack_env.meta.get("ok"):
            raise RuntimeError(f"Path B HELLO failed: type={ack_env.msg_type} ack={ack_env.meta}")

        host_proc = HostProcess(
            HostConfig(
                command=tuple(shlex.split(host_cmd)),
                env=host_env,
                reset_timeout=60.0,
                step_timeout=30.0,
                start_timeout=120.0,
                name="mp_parity_host",
            )
        )
        mp_env = MultiplayerEnv(host_proc, vocab, env_cfg, rng_seed=42)

        for ep_idx, (ep_label, lineup, comm_on, seed_int) in enumerate(schedule):
            t_ep = time.perf_counter()
            n_seats = len(lineup)
            cfg_key = f"{n_seats}p_{'comm_on' if comm_on else 'comm_off'}"

            # Reset Path B episode state (clears server-side CycleBan)
            sock.sendall(encode_message(WireMessageType.STATE_EVENT, {"event": "run_started", "seat": -1, "board_epoch": ep_idx}))

            obs, term = mp_env.reset(
                seed=seed_int,
                characters=lineup,
                ascension=0,
                comm_enabled=comm_on,
            )
            cb_a = [
                CycleBan(
                    vocab,
                    commit_select=False,
                    mode="mask",
                    mask_dominated_potion_discard=True,
                )
                for _ in range(n_seats)
            ]
            ep_steps = 0
            ep_matches = 0
            ep_max_floor = 0

            while obs is not None and term is None and ep_steps < max_decisions_per_ep:
                s = int(obs.seat)
                ns = int(obs.n_seats)
                kind_int = int(obs.raw_frame.gvals[G.KIND])
                kind_name = KIND_NAMES.get(kind_int, f"KIND_{kind_int}")
                ep_max_floor = max(ep_max_floor, int(obs.raw_frame.gvals[G.TOTAL_FLOOR]))

                # ---- Path A: `eval_mp_batched.BatchedStudentPolicy` ----
                adapted_a = strip_frame_trailers(
                    obs.ego_frame,
                    keep_structured_refs=bool(policy_a.tok.config.structured_obs),
                    keep_public_inputs_v2=bool(policy_a.tok.config.public_inputs_v2),
                )
                n_sh = int(adapted_a.n_actions)
                sample_a = policy_a.tok.encode(adapted_a)
                cb_a[s].observe(adapted_a, sample_a)

                c_on = bool(obs.comm_enabled) and (ns > 1)
                c_mode = COMM_MODE_SOLO if ns == 1 else (COMM_MODE_ON if c_on else COMM_MODE_OFF)
                priv_opts_a = (
                    emb._private_snapshots_to_comm_options_compat(obs.teammate_private_screens)
                    if c_on
                    else []
                )
                w_rel = tuple(bool(x) for x in getattr(obs, "waiting_rel_seats", ()))
                if len(w_rel) != ns:
                    w_rel = tuple(False for _ in range(ns))

                acts_a, _probs_a, logits_a_list = policy_a.infer_batch(
                    [sample_a],
                    n_sh_list=[n_sh],
                    n_seats_list=[ns],
                    comm_modes=[c_mode],
                    comm_ons=[c_on],
                    comm_opts_list=[priv_opts_a],
                    wait_legal_list=[False],
                    disable_wait_list=[True],
                    waiting_rel_list=[w_rel],
                    wait_streak_list=[0],
                    max_wait_streak_list=[64],
                    need_probs_list=[False],
                    return_logits=True,
                )
                ego_act_a = int(acts_a[0])
                logits_a = logits_a_list[0] if logits_a_list else np.zeros(n_sh, dtype=np.float32)
                host_act_a = int(obs.legal_host_actions[ego_act_a])

                if cb_a[s].observed is not None:
                    if ego_act_a in cb_a[s].active_bans:
                        cb_a[s].observed = None
                    else:
                        cb_a[s].record(adapted_a, ego_act_a)

                # ---- Path B: Raw SPOB -> SeatPerspectiveFilter -> TCP -> mod_bridge server ----
                raw_spob = bytes(obs.raw_frame.payload)
                seat_spob, kept_orig = filter_spob_actions_for_seat(raw_spob, s)
                wire_comm = (
                    private_snapshots_to_wire_comm(obs.teammate_private_screens, acting_seat=s, n_seats=ns)
                    if c_on
                    else []
                )
                host_to_ego = {int(h): ei for ei, h in enumerate(obs.legal_host_actions)}

                # ---- Advisor Path (seat == 0, mode="advisor"): run BEFORE partner query to also
                #      verify advisor queries are idempotent and never perturb partner state! ----
                if verify_advisor and s == 0:
                    sample_adv_a = policy_a.tok.encode(adapted_a)
                    one_shot_cb = CycleBan(
                        vocab,
                        commit_select=False,
                        mode="mask",
                        mask_dominated_potion_discard=True,
                    )
                    one_shot_cb.observe(adapted_a, sample_adv_a)
                    acts_adv_a, probs_adv_a_list, logits_adv_a_list = policy_a.infer_batch(
                        [sample_adv_a],
                        n_sh_list=[n_sh],
                        n_seats_list=[ns],
                        comm_modes=[c_mode],
                        comm_ons=[c_on],
                        comm_opts_list=[priv_opts_a],
                        wait_legal_list=[False],
                        disable_wait_list=[True],
                        waiting_rel_list=[w_rel],
                        wait_streak_list=[0],
                        max_wait_streak_list=[64],
                        need_probs_list=[True],
                        return_logits=True,
                    )
                    ego_adv_a = int(acts_adv_a[0])
                    host_adv_a = int(obs.legal_host_actions[ego_adv_a])
                    probs_adv_a = np.asarray(probs_adv_a_list[0], dtype=np.float64)
                    logits_adv_a = logits_adv_a_list[0] if logits_adv_a_list else np.zeros(n_sh, dtype=np.float32)

                    adv_meta = {
                        "seat": s,
                        "n_seats": ns,
                        "mode": "advisor",
                        "allow_wait": False,
                        "comm_mode": c_on,
                        "board_epoch": ep_steps + 1,
                        "teammate_comm": wire_comm,
                        "waiting_rel_seats": list(w_rel),
                        "wait_streak": 0,
                        "max_wait_streak": 64,
                    }
                    sock.sendall(encode_message(WireMessageType.DECISION_REQUEST, adv_meta, seat_spob))
                    adv_env = _recv_envelope(sock)
                    if adv_env.msg_type != WireMessageType.DECISION_REPLY:
                        raise RuntimeError(f"Expected advisor DECISION_REPLY, got {adv_env.msg_type}: {adv_env.meta}")
                    adv_reply = adv_env.meta
                    seat_adv_b = int(adv_reply["action_index"])
                    host_adv_b = int(kept_orig[seat_adv_b])

                    # Probability diff across all legal actions
                    probs_adv_b = adv_reply.get("probs") or []
                    step_adv_pdiff = 0.0
                    for sb_i, pb in enumerate(probs_adv_b):
                        if 0 <= sb_i < len(kept_orig):
                            ei = host_to_ego.get(int(kept_orig[sb_i]))
                            if ei is not None and ei < len(probs_adv_a):
                                step_adv_pdiff = max(step_adv_pdiff, abs(float(probs_adv_a[ei]) - float(pb)))
                    if step_adv_pdiff > report.advisor_seat0_max_prob_diff:
                        report.advisor_seat0_max_prob_diff = step_adv_pdiff

                    step_adv_ldiff: float | None = None
                    for item in adv_reply.get("top_k") or ():
                        if item.get("is_wait"):
                            continue
                        sb_i = int(item["action_index"])
                        if 0 <= sb_i < len(kept_orig) and "logit" in item:
                            ei = host_to_ego.get(int(kept_orig[sb_i]))
                            if ei is not None and ei < len(logits_adv_a) and np.isfinite(logits_adv_a[ei]):
                                d = abs(float(logits_adv_a[ei]) - float(item["logit"]))
                                step_adv_ldiff = d if step_adv_ldiff is None else max(step_adv_ldiff, d)
                    if step_adv_ldiff is not None and step_adv_ldiff > report.advisor_seat0_max_logit_diff:
                        report.advisor_seat0_max_logit_diff = step_adv_ldiff

                    report.advisor_seat0_decisions += 1
                    if host_adv_a == host_adv_b:
                        report.advisor_seat0_top1_matched += 1
                    else:
                        ego_adv_b = host_to_ego.get(host_adv_b, -1)
                        report.advisor_mismatches.append(
                            MismatchRecord(
                                episode_label=ep_label,
                                step=ep_steps,
                                kind=kind_name,
                                n_seats=ns,
                                seat=s,
                                comm_on=c_on,
                                n_actions=n_sh,
                                host_act_a=host_adv_a,
                                host_act_b=host_adv_b,
                                top2_margin_a=_compute_top2_margin(logits_adv_a),
                                logit_a_chosen=float(logits_adv_a[ego_adv_a]) if 0 <= ego_adv_a < len(logits_adv_a) else float("nan"),
                                logit_a_other=float(logits_adv_a[ego_adv_b]) if 0 <= ego_adv_b < len(logits_adv_a) else float("nan"),
                                max_abs_logit_diff=step_adv_ldiff,
                            )
                        )

                    # Idempotency spot-check: repeat exact same advisor query on every 5th seat-0 step
                    if report.advisor_seat0_decisions % 5 == 1:
                        sock.sendall(encode_message(WireMessageType.DECISION_REQUEST, adv_meta, seat_spob))
                        adv_env2 = _recv_envelope(sock)
                        adv_reply2 = adv_env2.meta
                        report.advisor_idempotent_checked += 1
                        if (
                            int(adv_reply2["action_index"]) == seat_adv_b
                            and adv_reply2.get("probs") == adv_reply.get("probs")
                        ):
                            report.advisor_idempotent_matched += 1

                req_meta = {
                    "seat": s,
                    "n_seats": ns,
                    "mode": "partner",
                    "allow_wait": False,
                    "comm_mode": c_on,
                    "board_epoch": ep_steps + 1,
                    "teammate_comm": wire_comm,
                    "waiting_rel_seats": list(w_rel),
                    "wait_streak": 0,
                    "max_wait_streak": 64,
                }
                sock.sendall(encode_message(WireMessageType.DECISION_REQUEST, req_meta, seat_spob))
                rep_env = _recv_envelope(sock)
                if rep_env.msg_type != WireMessageType.DECISION_REPLY:
                    raise RuntimeError(f"Expected DECISION_REPLY, got type={rep_env.msg_type} payload={rep_env.meta}")
                reply = rep_env.meta

                seat_act_b = int(reply["action_index"])
                host_act_b = int(kept_orig[seat_act_b])

                # Compare max logit diff on top_k entries when available
                step_max_ldiff: float | None = None
                for item in reply.get("top_k") or ():
                    if item.get("is_wait"):
                        continue
                    sb_i = int(item["action_index"])
                    if 0 <= sb_i < len(kept_orig) and "logit" in item:
                        hb_i = int(kept_orig[sb_i])
                        ei = host_to_ego.get(hb_i)
                        if ei is not None and ei < len(logits_a) and np.isfinite(logits_a[ei]):
                            d = abs(float(logits_a[ei]) - float(item["logit"]))
                            step_max_ldiff = d if step_max_ldiff is None else max(step_max_ldiff, d)
                if step_max_ldiff is not None and step_max_ldiff > report.max_abs_logit_diff:
                    report.max_abs_logit_diff = step_max_ldiff

                matched = (host_act_a == host_act_b)
                report.total_decisions += 1
                report.by_kind[kind_name][1] += 1
                report.by_config[cfg_key][1] += 1
                if matched:
                    report.matched_decisions += 1
                    report.by_kind[kind_name][0] += 1
                    report.by_config[cfg_key][0] += 1
                    ep_matches += 1
                else:
                    margin = _compute_top2_margin(logits_a)
                    ego_b = host_to_ego.get(host_act_b, -1)
                    la_chosen = float(logits_a[ego_act_a]) if 0 <= ego_act_a < len(logits_a) else float("nan")
                    la_other = float(logits_a[ego_b]) if 0 <= ego_b < len(logits_a) else float("nan")
                    report.mismatches.append(
                        MismatchRecord(
                            episode_label=ep_label,
                            step=ep_steps,
                            kind=kind_name,
                            n_seats=ns,
                            seat=s,
                            comm_on=c_on,
                            n_actions=n_sh,
                            host_act_a=host_act_a,
                            host_act_b=host_act_b,
                            top2_margin_a=margin,
                            logit_a_chosen=la_chosen,
                            logit_a_other=la_other,
                            max_abs_logit_diff=step_max_ldiff,
                        )
                    )

                if _has_mend_option(obs.raw_frame, mend_key_id):
                    report.mend_decisions += 1
                    if matched:
                        report.mend_matched += 1
                if c_on and len(wire_comm) > 0:
                    report.comm_nonempty_decisions += 1
                    if matched:
                        report.comm_nonempty_matched += 1
                if not c_on:
                    report.comm_off_decisions += 1
                    if matched:
                        report.comm_off_matched += 1

                # Advance game strictly with Path A's action!
                obs, done, sinfo = mp_env.step(ego_act_a)
                if done:
                    term = sinfo.terminal
                ep_steps += 1

            ep_dt = time.perf_counter() - t_ep
            ep_summary = {
                "label": ep_label,
                "n_seats": n_seats,
                "comm_on": comm_on,
                "seed": seed_int,
                "steps": ep_steps,
                "matched": ep_matches,
                "max_floor": ep_max_floor,
                "elapsed_s": round(ep_dt, 2),
            }
            report.episodes_summary.append(ep_summary)
            print(
                f"[Parity {ep_label}] seats={n_seats} comm={'on' if comm_on else 'off'} "
                f"steps={ep_steps} matched={ep_matches}/{ep_steps} floor={ep_max_floor} ({ep_dt:.1f}s)",
                flush=True,
            )
    finally:
        try:
            sock.close()
        except Exception:
            pass
        if host_proc is not None:
            try:
                host_proc.close()
            except Exception:
                pass
        loop.call_soon_threadsafe(loop.stop)
        server_thread.join(timeout=5.0)

    return report


def print_report(report: ParityReport) -> None:
    print()
    print("=== Two-Path E2E Parity Report (Path A: eval_mp_batched vs Path B: TCP mod_bridge) ===")
    print(f"Total decisions:        {report.total_decisions}")
    print(f"Exact matches:          {report.matched_decisions} ({report.match_rate:.4f}%)")
    print(f"Total mismatches:       {len(report.mismatches)}")
    print(f"Max |logit_A - logit_B| (top-k): {report.max_abs_logit_diff:.6f}")
    print(f"MEND rest decisions:    {report.mend_matched}/{report.mend_decisions}")
    print(f"comm_on non-empty steps:{report.comm_nonempty_matched}/{report.comm_nonempty_decisions}")
    print(f"comm_off steps:         {report.comm_off_matched}/{report.comm_off_decisions}")
    if report.advisor_seat0_decisions > 0:
        adv_rate = 100.0 * report.advisor_seat0_top1_matched / report.advisor_seat0_decisions
        print()
        print("=== Advisor Path (seat=0, mode='advisor', interleaved before partner) ===")
        print(f"Advisor seat0 frames:   {report.advisor_seat0_decisions}")
        print(f"Advisor top-1 matches:  {report.advisor_seat0_top1_matched}/{report.advisor_seat0_decisions} ({adv_rate:.4f}%)")
        print(f"Advisor max |prob_A - prob_B|:   {report.advisor_seat0_max_prob_diff:.8f}")
        print(f"Advisor max |logit_A - logit_B|: {report.advisor_seat0_max_logit_diff:.6f}")
        print(f"Advisor idempotent repeat check: {report.advisor_idempotent_matched}/{report.advisor_idempotent_checked}")
    print()
    print("By (n_seats, comm_mode):")
    for cfg_key in sorted(report.by_config):
        m, t = report.by_config[cfg_key]
        print(f"  {cfg_key:<14} {m:5d}/{t:<5d} ({100.0 * m / t:6.2f}%)")
    print()
    print("By DecisionKind:")
    for kind_name in sorted(report.by_kind):
        m, t = report.by_kind[kind_name]
        print(f"  {kind_name:<14} {m:5d}/{t:<5d} ({100.0 * m / t:6.2f}%)")
    if report.mismatches:
        print()
        print("Mismatches (every occurrence):")
        for mm in report.mismatches:
            print(
                f"  ep={mm.episode_label} step={mm.step} kind={mm.kind} seats={mm.n_seats} "
                f"seat={mm.seat} comm={mm.comm_on} n_act={mm.n_actions} "
                f"actA={mm.host_act_a} actB={mm.host_act_b} "
                f"top2_margin_A={mm.top2_margin_a:.6f} "
                f"(zA_chosen={mm.logit_a_chosen:.5f}, zA_B={mm.logit_a_other:.5f}, "
                f"max_ldiff={mm.max_abs_logit_diff})"
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Two-path E2E parity verifier: eval_mp_batched vs mod_bridge TCP server")
    ap.add_argument("--ckpt", required=True, type=Path, help="Path to M1 4M student checkpoint (.pt)")
    ap.add_argument("--vocab-dir", required=True, type=Path, help="Directory with vocab.json & catalog.json")
    ap.add_argument("--host-cmd", required=True, type=str, help="SpireHost launch command (e.g. run_spirehost_mac.sh)")
    ap.add_argument("--mopd-mp-dir", required=True, type=Path, help="Directory containing eval_mp_batched.py & mp_env.py")
    ap.add_argument("--episodes-2p", type=int, default=4)
    ap.add_argument("--episodes-4p", type=int, default=4)
    ap.add_argument("--max-host-steps", type=int, default=1200)
    ap.add_argument("--max-decisions-per-ep", type=int, default=250)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--no-advisor", action="store_true", help="Skip seat=0 mode='advisor' interleaved verification")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    report = run_two_path_parity(
        ckpt_path=args.ckpt,
        vocab_dir=args.vocab_dir,
        host_cmd=args.host_cmd,
        mopd_mp_dir=args.mopd_mp_dir,
        episodes_2p=args.episodes_2p,
        episodes_4p=args.episodes_4p,
        max_host_steps=args.max_host_steps,
        max_decisions_per_ep=args.max_decisions_per_ep,
        device=args.device,
        use_bf16=bool(args.bf16),
        verify_advisor=not bool(args.no_advisor),
    )
    print_report(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "total_decisions": report.total_decisions,
                    "matched_decisions": report.matched_decisions,
                    "match_rate": report.match_rate,
                    "max_abs_logit_diff": report.max_abs_logit_diff,
                    "advisor_seat0_decisions": report.advisor_seat0_decisions,
                    "advisor_seat0_top1_matched": report.advisor_seat0_top1_matched,
                    "advisor_seat0_max_prob_diff": report.advisor_seat0_max_prob_diff,
                    "advisor_seat0_max_logit_diff": report.advisor_seat0_max_logit_diff,
                    "advisor_idempotent_checked": report.advisor_idempotent_checked,
                    "advisor_idempotent_matched": report.advisor_idempotent_matched,
                    "mend_decisions": report.mend_decisions,
                    "mend_matched": report.mend_matched,
                    "comm_nonempty_decisions": report.comm_nonempty_decisions,
                    "comm_nonempty_matched": report.comm_nonempty_matched,
                    "comm_off_decisions": report.comm_off_decisions,
                    "comm_off_matched": report.comm_off_matched,
                    "by_config": {k: {"matched": v[0], "total": v[1]} for k, v in report.by_config.items()},
                    "by_kind": {k: {"matched": v[0], "total": v[1]} for k, v in report.by_kind.items()},
                    "episodes": report.episodes_summary,
                    "mismatches": [vars(m) for m in report.mismatches],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    ok = (
        report.total_decisions > 0
        and len(report.mismatches) == 0
        and len(report.advisor_mismatches) == 0
        and report.advisor_idempotent_matched == report.advisor_idempotent_checked
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
