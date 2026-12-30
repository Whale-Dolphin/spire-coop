"""Local loopback-only (127.0.0.1) TCP inference server for the STS2 multiplayer AI mod.

Speaks Protocol v1:
  - Enforces HELLO / HELLO_ACK fail-closed handshake (schema/vocab/catalog/sts2_sha256/reset_flags).
  - Multiplexes all AI partner seats + optional local advisor on one TCP connection.
  - Validates seat perspective, allow_wait legality, and fair-play comm invariants on every request.
  - Manages per-seat CycleBan lifecycle via STATE_EVENT ("run_started" / "run_ended").
  - Defaults to greedy decoding (temperature=0.0), enable_wait=False (switchable), comm_on
    with graceful degradation to comm_off when teammate private screens are unavailable.
  - Loads `mp_spire_student/1` (M1/M2) or `team_global_b2/1` (Global B2) by the checkpoint's format.
  - Human-lead co-op assist for partner seats (default ON, see `coop_assist.py`): follow human
    map / shared-event votes, never take a treasure relic another seat claimed, and let humans
    vote first (paced `awaiting_human` ERROR replies the mod retries with a fresh frame).
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

from spire_coop import __version__ as SPIRE_COOP_VERSION
from spire_coop.mod_bridge.backend import DummyPolicyBackend, PolicyBackend, load_policy_backend
from spire_coop.mod_bridge.coop_assist import (
    AssistConfig,
    SeatRoles,
    apply_coop_assist,
    parse_vote_screen,
    pending_human_seats,
    should_defer_for_humans,
)
from spire_coop.mod_bridge.device import DEVICE_CHOICES, DTYPE_CHOICES, resolve_inference_device
from spire_coop.mod_bridge.perspective import FairnessViolationError, validate_decision_request
from spire_coop.mod_bridge.protocol import (
    PROTOCOL_VERSION,
    SCHEMA_VERSION,
    WireMessageType,
    WireProtocolError,
    read_envelope,
    write_envelope,
)


def _parse_semver(version: str) -> tuple[int, ...] | None:
    parts = [p for p in str(version or "").strip().lstrip("vV").split(".") if p]
    if not parts:
        return None
    nums: list[int] = []
    for p in parts:
        digits = ""
        for ch in p:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            return None
        nums.append(int(digits))
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])


@dataclass(frozen=True)
class HandshakeExpectation:
    schema_version: int = SCHEMA_VERSION
    vocab_hash: int | None = None
    catalog_hash: int | None = None
    sts2_sha256: str | None = None
    reset_flags: int | None = None
    min_mod_version: str = "0.1.0"
    actor_hash: str | None = None


class _TeamWinSession:
    """One low-priority, non-queued critic job per client. No work for legacy clients."""

    def __init__(self, factory: Callable, log: Callable) -> None:
        self.factory = factory
        self.log = log
        self.predictor = None
        self.task = None
        self.next_at = 0.0

    def stop(self) -> None:
        if self.task is not None:
            self.task.cancel()
        self.predictor = None

    def schedule(self, writer, ticket: int, spob: bytes, seat: int) -> None:
        if self.task is not None and not self.task.done():
            return
        if time.monotonic() >= self.next_at:
            self.task = asyncio.create_task(self._send(writer, ticket, spob, seat))

    async def _send(self, writer, ticket: int, spob: bytes, seat: int) -> None:
        try:
            if self.predictor is None:
                self.predictor = await asyncio.to_thread(self.factory)
            p = await asyncio.to_thread(self.predictor.predict, spob, seat)
            self.next_at = time.monotonic() + 2.0
        except Exception as exc:
            self.log(f"Team win estimate unavailable: {exc}")
            self.next_at = time.monotonic() + 30.0
            p = None
        try:
            event = {"event": "team_win", "team_win_ticket": ticket, "p_win": p}
            digest = getattr(self.predictor, "critic_hash", None)
            if isinstance(digest, str) and p is not None:
                event["critic_hash"] = digest
            await write_envelope(writer, WireMessageType.STATE_EVENT, event)
        except (ConnectionError, RuntimeError):
            pass


class MultiplayerInferenceServer:
    """Asyncio loopback TCP server wrapping a `PolicyBackend`."""

    def __init__(
        self,
        backend: PolicyBackend,
        expectation: HandshakeExpectation | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 19042,
        assist: AssistConfig | None = None,
        log_decisions: bool = False,
    ) -> None:
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError(f"Refusing to bind non-loopback address: {host}")
        self._backend = backend
        self._expect = expectation or HandshakeExpectation()
        self._host = host
        self._port = port
        self._server: asyncio.AbstractServer | None = None
        self._intention_cache: dict[int, dict[str, Any]] = {}
        self._assist = assist if assist is not None else AssistConfig()
        self._roles = SeatRoles()
        self._had_client = False
        self._active_clients = 0
        self._last_activity_ts = time.monotonic()
        # (seat, vote-screen key) -> monotonic time the seat first asked on that screen.
        self._vote_first_seen: dict[tuple[int, tuple[int, ...]], float] = {}
        self._log_decisions = bool(log_decisions)
        self._clock = time.monotonic

    @property
    def seat_roles(self) -> SeatRoles:
        return self._roles

    def _log(self, msg: str) -> None:
        if self._log_decisions:
            print(f"[spire-coop-mod-server] {msg}", flush=True)

    @property
    def bound_port(self) -> int:
        if self._server is None or not self._server.sockets:
            return 0
        return int(self._server.sockets[0].getsockname()[1])

    def idle_limit(self, initial: float, after_disconnect: float) -> float:
        # An auto-woken server can keep Steam tracking the game after it exits.
        # A port probe must not shorten the initial installation grace period.
        if self._had_client and after_disconnect > 0:
            return min(initial, after_disconnect)
        return initial

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self._host, self._port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    def _validate_hello(self, meta: dict[str, Any]) -> str | None:
        if int(meta.get("protocol_version", -1)) != PROTOCOL_VERSION:
            return f"protocol_version mismatch: got {meta.get('protocol_version')}, expected {PROTOCOL_VERSION}"
        if int(meta.get("schema_version", -1)) != self._expect.schema_version:
            return f"schema_version mismatch: got {meta.get('schema_version')}, expected {self._expect.schema_version}"
        if self._expect.vocab_hash is not None and int(meta.get("vocab_hash", 0)) != self._expect.vocab_hash:
            return f"vocab_hash mismatch: got {meta.get('vocab_hash')}, expected {self._expect.vocab_hash}"
        if self._expect.catalog_hash is not None and int(meta.get("catalog_hash", 0)) != self._expect.catalog_hash:
            return f"catalog_hash mismatch: got {meta.get('catalog_hash')}, expected {self._expect.catalog_hash}"
        if self._expect.sts2_sha256 is not None:
            got_sha = str(meta.get("sts2_sha256", "")).lower()
            if got_sha != self._expect.sts2_sha256.lower():
                return f"sts2_sha256 mismatch: got {got_sha}, expected {self._expect.sts2_sha256}"
        if self._expect.reset_flags is not None and int(meta.get("reset_flags", -1)) != self._expect.reset_flags:
            return f"reset_flags mismatch: got {meta.get('reset_flags')}, expected {self._expect.reset_flags}"
        got_mod_ver = str(meta.get("mod_version", "") or "").strip()
        if got_mod_ver and self._expect.min_mod_version:
            got_v = _parse_semver(got_mod_ver)
            min_v = _parse_semver(self._expect.min_mod_version)
            if got_v is not None and min_v is not None and got_v < min_v:
                return f"mod_version too old: got {got_mod_ver}, min_mod_version={self._expect.min_mod_version}"
        return None

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        win = None
        handshaked = False
        global_actions = False
        deferred: set[asyncio.Task[None]] = set()
        self._active_clients += 1
        self._last_activity_ts = self._clock()
        try:
            while True:
                env = await read_envelope(reader)
                if env is None:
                    break
                self._last_activity_ts = self._clock()

                if env.msg_type == WireMessageType.PING:
                    await write_envelope(writer, WireMessageType.PONG, {"ts_ms": env.meta.get("ts_ms", 0)})
                    continue

                if env.msg_type == WireMessageType.GOODBYE:
                    break

                if env.msg_type == WireMessageType.HELLO:
                    err = self._validate_hello(env.meta)
                    backend_global = bool(getattr(self._backend, "supports_global_actions", False))
                    global_actions = err is None and backend_global and bool(env.meta.get("global_actions", False))
                    launcher_ver = os.environ.get("SPIRECOOP_APP_VERSION") or SPIRE_COOP_VERSION
                    dev_label = str(getattr(self._backend, "device_label", "") or self._backend.device)
                    ack = {
                        "protocol_version": PROTOCOL_VERSION,
                        "ok": err is None,
                        "error": err,
                        "model_format": self._backend.model_format,
                        "actor_hash": self._expect.actor_hash,
                        "supports_wait": self._backend.supports_wait,
                        "supports_comm": self._backend.supports_comm,
                        "device": self._backend.device,
                        "device_label": dev_label,
                        "dtype": str(getattr(self._backend, "dtype", "fp32")),
                        "global_actions": global_actions,
                        "coop_assist": self._assist.to_json(),
                        "launcher_version": launcher_ver,
                        "min_mod_version": self._expect.min_mod_version,
                    }
                    self._log(
                        f"HELLO ok={err is None} format={self._backend.model_format} "
                        f"device={self._backend.device} dtype={ack['dtype']} global_actions={global_actions} "
                        f"coop_assist={ack['coop_assist']}"
                    )
                    await write_envelope(writer, WireMessageType.HELLO_ACK, ack)
                    if err is not None:
                        break
                    if self._had_client:
                        self._backend.reset_episode()
                        self._roles.reset()
                    self._had_client = True
                    handshaked = True
                    continue

                if not handshaked:
                    await write_envelope(
                        writer,
                        WireMessageType.ERROR,
                        {
                            "request_id": env.meta.get("request_id"),
                            "code": "no_handshake",
                            "message": "Must complete HELLO handshake before sending requests.",
                        },
                    )
                    break

                if env.msg_type == WireMessageType.STATE_EVENT:
                    event_name = str(env.meta.get("event", ""))
                    if win is not None and event_name in ("run_started", "run_ended", "team_win_off"):
                        win.stop()
                        win = None
                    if event_name in ("run_started", "run_ended"):
                        self._intention_cache.clear()
                        self._backend.reset_episode()
                        self._roles.reset()
                        self._vote_first_seen.clear()
                    elif event_name in ("room_entered", "turn_started", "combat_ended"):
                        self._intention_cache.clear()
                    elif event_name in ("teammate_acted", "teammate_ended_turn"):
                        actor = env.meta.get("seat")
                        if isinstance(actor, int):
                            self._intention_cache.pop(actor, None)
                    continue

                if env.msg_type == WireMessageType.DECISION_REQUEST:
                    task = await self._handle_decision(
                        writer, env.meta, env.binary_payload, global_actions=global_actions
                    )
                    if isinstance(task, asyncio.Task):
                        deferred.add(task)
                        task.add_done_callback(deferred.discard)
                    elif task is True:
                        ticket = env.meta.get("team_win_ticket")
                        factory = getattr(self._backend, "win_factory", None)
                        if factory is not None and type(ticket) is int and 0 < ticket < 2**63:
                            if win is None:
                                win = _TeamWinSession(factory, self._log)
                            win.schedule(writer, ticket, env.binary_payload, env.meta["seat"])
                        elif win is not None:
                            win.stop()
                            win = None
                    continue

                await write_envelope(
                    writer,
                    WireMessageType.ERROR,
                    {
                        "request_id": env.meta.get("request_id"),
                        "code": "unexpected_message",
                        "message": f"Unsupported message type {env.msg_type.name}.",
                    },
                )
        except WireProtocolError:
            # Drop malformed / HTTP traffic silently without echoing back HTTP responses.
            pass
        finally:
            if win is not None:
                win.stop()
            self._active_clients = max(0, self._active_clients - 1)
            self._last_activity_ts = self._clock()
            if deferred:
                await asyncio.gather(*deferred, return_exceptions=True)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _send_deferred(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        # Paced so the mod (0.2 s brain tick) re-asks about once per poll period, with a fresh frame.
        await asyncio.sleep(self._assist.defer_poll_s)
        try:
            await write_envelope(writer, WireMessageType.ERROR, payload)
        except (ConnectionError, RuntimeError):
            pass

    async def _handle_decision(
        self,
        writer: asyncio.StreamWriter,
        meta: dict[str, Any],
        spob: bytes,
        *,
        global_actions: bool = False,
    ) -> asyncio.Task[None] | bool | None:
        """Return True only after a valid decision, a task for deferral, or None for an error."""
        req_id = meta.get("request_id")
        try:
            validate_decision_request(meta, spob, allow_global_actions=global_actions)
        except (ValueError, FairnessViolationError) as exc:
            await write_envelope(
                writer,
                WireMessageType.ERROR,
                {"request_id": req_id, "code": "invalid_request", "message": str(exc)},
            )
            return None

        seat = int(meta["seat"])
        mode = str(meta.get("mode", "partner"))
        allow_wait = bool(meta.get("allow_wait", False))
        comm_mode = bool(meta.get("comm_mode", False))
        board_epoch = int(meta.get("board_epoch", 0))
        teammate_comm = list(meta.get("teammate_comm") or [])
        waiting_rel_seats = tuple(bool(x) for x in (meta.get("waiting_rel_seats") or ()))
        wait_streak = int(meta.get("wait_streak", 0))
        max_wait_streak = int(meta.get("max_wait_streak", 64))
        frame_is_ego = bool(meta.get("frame_is_ego", False))
        is_global = bool(meta.get("global_actions", False))
        n_seats = int(meta.get("n_seats", 0)) or None

        self._roles.note_request(seat, mode, meta)
        screen = parse_vote_screen(spob) if mode == "partner" else None
        human_seats = self._roles.human_seats(screen.n_seats if screen is not None else (n_seats or 4))
        # Newer mods send `human_seats` and hold vote requests until humans voted (their own
        # `mp_m1_human_first_wait_s` gate); deferring again here would only stack the two timeouts.
        client_gates_humans = isinstance(meta.get("human_seats"), list)
        if screen is not None and not client_gates_humans:
            key = (seat, screen.screen_key)
            now = self._clock()
            first_seen = self._vote_first_seen.setdefault(key, now)
            if should_defer_for_humans(screen, human_seats, first_seen_s=first_seen, now_s=now, cfg=self._assist):
                pending = sorted(pending_human_seats(screen, human_seats))
                waited = round(now - first_seen, 3)
                self._log(f"DEFER seat={seat} screen={screen.kind} awaiting_human={pending} waited_s={waited}")
                payload = {
                    "request_id": req_id,
                    "code": "awaiting_human",
                    "message": f"waiting for human seats {pending} to vote on {screen.kind} ({waited}s)",
                }
                return asyncio.create_task(self._send_deferred(writer, payload))

        # global_actions can only be negotiated with a backend that supports it (see HELLO).
        extra_kwargs: dict[str, Any] = {}
        if getattr(self._backend, "supports_global_actions", False):
            extra_kwargs = {"global_actions": is_global, "human_seats": human_seats}

        t0 = time.perf_counter()
        try:
            out = self._backend.infer(
                spob,
                seat=seat,
                allow_wait=allow_wait,
                comm_mode=comm_mode,
                teammate_comm=teammate_comm,
                waiting_rel_seats=waiting_rel_seats,
                wait_streak=wait_streak,
                max_wait_streak=max_wait_streak,
                frame_is_ego=frame_is_ego,
                mode=mode,
                **extra_kwargs,
            )
        except Exception as exc:
            await write_envelope(
                writer,
                WireMessageType.ERROR,
                {"request_id": req_id, "code": "inference_error", "message": str(exc)},
            )
            return None
        latency_ms = (time.perf_counter() - t0) * 1000.0

        assist_json: dict[str, Any] | None = None
        if mode == "partner" and screen is not None and not out.is_wait:
            decision = apply_coop_assist(
                screen,
                policy_action_index=out.action_index,
                probs=out.probs,
                human_seats=human_seats,
                cfg=self._assist,
            )
            if decision is not None:
                assist_json = decision.to_json()
                if decision.changed:
                    out = dataclasses.replace(
                        out,
                        action_index=decision.action_index,
                        action_prob=float(out.probs[decision.action_index]),
                    )
                self._log(f"ASSIST seat={seat} {assist_json}")

        # Defensive guarantee: never return is_wait=True when allow_wait=False.
        if not allow_wait and out.is_wait:
            await write_envelope(
                writer,
                WireMessageType.ERROR,
                {
                    "request_id": req_id,
                    "code": "backend_wait_violation",
                    "message": "Backend returned WAIT when allow_wait=False.",
                },
            )
            return None

        if mode != "advisor":
            self._intention_cache[seat] = {
                "is_wait": out.is_wait,
                "action_index": out.action_index,
                "prob": round(out.action_prob, 6),
                "top_k": out.top_k[:3],
            }

        reply = {
            "request_id": req_id,
            "seat": seat,
            "board_epoch": board_epoch,
            "is_wait": out.is_wait,
            "action_index": out.action_index,
            "action_prob": out.action_prob,
            "wait_prob": out.wait_prob,
            "probs": out.probs,
            "value": out.value,
            "top_k": out.top_k,
            "comm_used": out.comm_used,
            "latency_ms": round(latency_ms, 3),
        }
        if out.extras:
            reply.update(out.extras)
            if "wait_for" in out.extras:
                self._log(f"WAIT seat={seat} wait_for={out.extras['wait_for']}")
        if assist_json is not None:
            reply["assist"] = assist_json
        await write_envelope(writer, WireMessageType.DECISION_REPLY, reply)
        return True


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Local loopback STS2 multiplayer AI inference server")
    ap.add_argument("--port", type=int, default=19042, help="Loopback TCP port (default: 19042; 0 = ephemeral)")
    ap.add_argument("--checkpoint", type=str, default=None, help="Local policy .pt path (outside repo)")
    ap.add_argument("--vocab-dir", type=str, default=None, help="Directory holding vocab.json + catalog.json")
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        help=(
            f"PyTorch device {DEVICE_CHOICES} (default: auto = probed cuda, else cpu). mps / mps-hybrid "
            "(blocks on mps, rest on cpu) only on request: on Apple Silicon mps is ~5x slower than cpu and "
            "mps-hybrid within ~0-15% of cpu"
        ),
    )
    ap.add_argument(
        "--dtype",
        choices=DTYPE_CHOICES,
        default="auto",
        help="Autocast precision (default: auto = bf16 on CUDA SM>=8, fp16 on older CUDA, fp32 on CPU / MPS)",
    )
    ap.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="torch CPU threads (default: min(2, cpu_count // 2); batch-1 frames do not scale further)",
    )
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    ap.add_argument(
        "--enable-wait",
        action="store_true",
        default=False,
        help="Enable combat WAIT action for M1/M2 checkpoints (default: disabled for M1 deployment)",
    )
    ap.add_argument(
        "--wait-logit-bias",
        type=float,
        default=None,
        help="Optional override for WAIT logit bias when --enable-wait is set",
    )
    ap.add_argument(
        "--comm-mode",
        choices=("on", "off"),
        default="on",
        help="Allow teammate comm_on mode (default: on; degrades to comm_off per request if unavailable)",
    )
    ap.add_argument("--no-cycle-ban", action="store_true", help="Disable per-seat CycleBan masking")
    ap.add_argument("--top-k", type=int, default=5, help="Number of top-k action candidates to return")
    ap.add_argument("--sts2-sha256", type=str, default=None, help="Optional sts2.dll SHA-256 handshake pin")
    ap.add_argument("--reset-flags", type=int, default=None, help="Optional reset_flags handshake pin (e.g. 15131)")
    ap.add_argument(
        "--allow-compat-vocab",
        action="store_true",
        help="Accept a newer game's vocab when it only appends entries to the checkpoint's vocab",
    )
    ap.add_argument(
        "--base-b2-ckpt",
        type=str,
        default=None,
        help="Optional solo B2 checkpoint providing tokenizer/student configs for team_global_b2/1 "
        "(default: built-in B2 configs)",
    )
    ap.add_argument(
        "--no-global-wait",
        action="store_true",
        help="team_global_b2/1: never WAIT for the seat whose action the team policy ranks first",
    )
    ap.add_argument("--no-follow-human", action="store_true", help="Do not follow human map / shared-event votes")
    ap.add_argument(
        "--no-avoid-treasure-collision",
        action="store_true",
        help="Allow partners to vote for a treasure relic another seat already claimed",
    )
    ap.add_argument(
        "--human-first-grace-s",
        type=float,
        default=20.0,
        help="Seconds partners wait for humans to vote first on map/shared-event/treasure (0 = never wait)",
    )
    ap.add_argument("--disconnect-exit-s", type=float, default=0.0, help="Shorter idle limit after a successful game handshake")
    ap.add_argument("--quiet", action="store_true", help="Do not log HELLO / assist / defer / wait decisions")
    ap.add_argument("--dummy", action="store_true", help="Run with game-free DummyPolicyBackend for smoke testing")
    ap.add_argument(
        "--idle-exit-s",
        type=float,
        default=0.0,
        help="Optional seconds with zero connected game clients before exiting to release GPU VRAM (0 = never)",
    )
    return ap


def assist_config_from_args(args: argparse.Namespace) -> AssistConfig:
    return AssistConfig(
        follow_human_map=not args.no_follow_human,
        follow_human_event=not args.no_follow_human,
        avoid_treasure_collision=not args.no_avoid_treasure_collision,
        human_first_grace_s=max(0.0, float(args.human_first_grace_s)),
    )


def main(argv: list[str] | None = None, *, on_listening: Callable[[], None] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.dummy:
        backend: PolicyBackend = DummyPolicyBackend()
        expect = HandshakeExpectation(sts2_sha256=args.sts2_sha256, reset_flags=args.reset_flags)
    else:
        if not args.checkpoint or not args.vocab_dir:
            ap.error("--checkpoint and --vocab-dir are required unless --dummy is passed.")
        dev = resolve_inference_device(
            args.device,
            args.dtype,
            args.cpu_threads,
            log=lambda m: print(m, flush=True),
        )
        os.environ.setdefault("OMP_NUM_THREADS", str(dev.cpu_threads))
        print(f"[spire-coop-mod-server] inference {dev.describe()}" + (f" ({dev.note})" if dev.note else ""), flush=True)
        backend = load_policy_backend(
            args.checkpoint,
            args.vocab_dir,
            inference_device=dev,
            temperature=args.temperature,
            enable_wait=args.enable_wait,
            wait_logit_bias=args.wait_logit_bias,
            comm_enabled=(args.comm_mode == "on"),
            use_cycle_ban=(not args.no_cycle_ban),
            top_k=args.top_k,
            allow_compat_vocab=args.allow_compat_vocab,
            base_b2_ckpt=args.base_b2_ckpt,
            global_wait=not args.no_global_wait,
        )
        with open(os.path.expanduser(args.checkpoint), "rb") as stream:
            actor_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        catalog_hash = int(getattr(backend, "catalog_hash", 0))
        expect = HandshakeExpectation(
            vocab_hash=int(getattr(backend, "vocab_hash", 0)),
            actor_hash=actor_hash,
            catalog_hash=catalog_hash if catalog_hash != 0 else None,
            sts2_sha256=args.sts2_sha256,
            reset_flags=args.reset_flags,
        )
    assist = assist_config_from_args(args)

    async def _run() -> None:
        server = MultiplayerInferenceServer(
            backend,
            expect,
            host="127.0.0.1",
            port=args.port,
            assist=assist,
            log_decisions=not args.quiet,
        )
        await server.start()
        print(
            f"[spire-coop-mod-server] listening on 127.0.0.1:{server.bound_port} "
            f"(format={backend.model_format}, device={backend.device}, "
            f"dtype={getattr(backend, 'dtype', 'fp32')}, "
            f"wait={backend.supports_wait}, comm={backend.supports_comm}, "
            f"global_actions={bool(getattr(backend, 'supports_global_actions', False))}, "
            f"coop_assist={assist.to_json()})",
            flush=True,
        )
        idle_s = max(0.0, float(args.idle_exit_s))
        try:
            if on_listening is not None:
                on_listening()
            if idle_s <= 0.0:
                await asyncio.Event().wait()
            else:
                while True:
                    await asyncio.sleep(1.0 if args.disconnect_exit_s > 0 else 5.0)
                    limit = server.idle_limit(idle_s, args.disconnect_exit_s)
                    if server._active_clients == 0 and (server._clock() - server._last_activity_ts) >= limit:
                        print(
                            f"[spire-coop-mod-server] Idle for {limit:.0f}s with no game connected; exiting to free GPU VRAM.",
                            flush=True,
                        )
                        break
        finally:
            await server.stop()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
