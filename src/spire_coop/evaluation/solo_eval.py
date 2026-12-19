#!/usr/bin/env python3
"""Parallel Native SpireHost Evaluator for `SpireToE2EStudent` (Mac MPS/CPU & CUDA).

Upgraded with `g4_opt/` speedups (zero semantics change):
  - Non-blocking `pipelined_step_hosts` across all active SpireHosts (replaces serial `step()`)
  - `encode_batch` + 4/6-char `ss==ts` deduplication (`teacher_matches_student_encode`)
  - `forward_student_packed` (skips padding & unused `ValueModule`; optional `--no-packed` fallback)
  - `BucketedTeacherRunner` for fast teacher agreement evaluation (`--with-teachers`, combat & OOC split)
  - Preserves exact `STUDENT_RESET_FLAGS = 15131` and unified `CycleBan` (NEVER cleared on auto-skip!)
  - Output JSON includes top-level `episodes` + pooled & per-char `teacher_agreement` (combat & OOC),
    100% compatible with `eval_spirehost_mopd.py --mode paired`.
"""
from __future__ import annotations

from spire_coop.config import (
    default_host_cmd,
    default_spirenet_panels_dir,
    default_teacher_dir,
    default_vocab_path,
)
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import numpy as np
import torch

from spire.host import HostConfig, HostProcess
from spire.model import ModelConfig, SpireNet
from spire.proto import Result
from spire.schema import G
from spire.tokenize import CYCLE_BAN_SLOTS, Sample, Tokenizer, TokenizerConfig
from spire.train import build
from spire.vocab import Catalog, Vocab

from spire_coop.runtime.fast_worker_ipc import pipelined_step_hosts, teacher_matches_student_encode
from spire_coop.solo.distill.trainer import SafeBucketedTeacherRunner
from spire_coop.runtime.frame_utils import (
    STUDENT_RESET_FLAGS,
    make_student_cycle_ban,
    make_teacher_cycle_ban,
    strip_frame_for_teacher,
)
from spire_coop.models.packed import (
    compute_native_jsd_loss_nosync,
    forward_student_packed,
    precompute_packed_meta,
    teacher_probs_from_logits_nosync,
)
from spire_coop.models.solo_student import (
    SpireToE2EStudent,
    StudentConfig,
    apply_cycle_ban_mask,
    make_student_tokenizer_config,
)

CHARS: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
TEACHER_FILENAMES: dict[str, str] = {
    "IRONCLAD": "IRONCLAD-S49-v41954-ema.pt",
    "SILENT": "SILENT-S35v3-v133333-ema.pt",
    "DEFECT": "DEFECT-S48-v31332-ema.pt",
    "REGENT": "REGENT-S58-v8515-ema.pt",
    "NECROBINDER": "NECROBINDER-S50-v43692-ema.pt",
    "FOOL": "FOOL-S44f-v186154-ema.pt",
}


def seed_to_wire(s: str | int) -> int:
    if isinstance(s, int):
        return int(s) & 0xFFFFFFFFFFFFFFFF
    s = s.strip()
    if s.isdigit():
        return int(s) & 0xFFFFFFFFFFFFFFFF
    h = 0
    for c in s.upper():
        h = (h * 31 + ord(c)) & 0xFFFFFFFF
    return h


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return max(0.0, ctr - rad), min(1.0, ctr + rad)


def build_legal_mask(samples: list[Sample], n_actions_list: list[int], a_pad: int, dev: torch.device) -> torch.Tensor:
    B = len(samples)
    mask = np.zeros((B, a_pad), dtype=np.bool_)
    for i, (s, n_a) in enumerate(zip(samples, n_actions_list)):
        na = min(int(n_a), a_pad)
        if na <= 0:
            continue
        mask[i, :na] = True
        bans = s.history[-CYCLE_BAN_SLOTS:]
        any_ban = False
        for b in bans:
            bi = int(b)
            if 1 <= bi <= na:
                mask[i, bi - 1] = False
                any_ban = True
        if any_ban and not mask[i, :na].any():
            mask[i, :na] = True
    return torch.from_numpy(mask).to(dev)


def eval_char(
    ch: str,
    seeds: list[str],
    student: SpireToE2EStudent,
    s_tok: Tokenizer,
    vocab: Vocab,
    catalog: Catalog,
    host_cmd: str,
    n_hosts: int,
    dev: torch.device,
    use_bf16: bool,
    use_packed: bool,
    use_teacher_graph: bool,
    teacher_ckpt: Path | None,
    done_by_seed: dict[str, dict[str, Any]] | None = None,
    jsonl_fh: Any | None = None,
) -> dict[str, Any]:
    cid = vocab["character"].index[ch]
    done_map = dict(done_by_seed or {})
    todo_seeds = [s for s in seeds if s not in done_map]
    if not todo_seeds:
        ordered = [done_map[s] for s in seeds if s in done_map]
        wins = sum(1 for ep in ordered if ep["win"])
        n = len(ordered)
        lo, hi = wilson_ci(wins, n)
        return {
            "wins": wins,
            "n": n,
            "win_rate": round(wins / max(1, n), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "episodes": ordered,
        }

    t_net: SpireNet | None = None
    t_runner: SafeBucketedTeacherRunner | None = None
    t_tok: Tokenizer | None = None
    shared_enc = False
    if teacher_ckpt is not None:
        ck = torch.load(str(teacher_ckpt), map_location="cpu", weights_only=True)
        t_tok = Tokenizer(vocab, build(TokenizerConfig, ck["extra"]["tokenizer"]))
        t_net = SpireNet(t_tok.layout, build(ModelConfig, ck["extra"]["model_config"]), catalog)
        t_net.load_state_dict(ck["ema"], strict=True)
        t_net.to(dev)
        t_net.eval()
        if dev.type != "mps":
            t_runner = SafeBucketedTeacherRunner(
                t_net,
                t_tok,
                split_tok=40,
                use_graphs=(dev.type == "cuda" and use_teacher_graph),
                dtype=(torch.bfloat16 if use_bf16 else torch.float32),
            )
        shared_enc = teacher_matches_student_encode(t_tok.config, s_tok.config)

    hosts = [HostProcess(HostConfig(command=(host_cmd,))) for _ in range(min(n_hosts, len(todo_seeds)))]
    episodes: list[dict[str, Any]] = list(done_map.values())
    ag_stats = {"cmb_n": 0, "cmb_ag": 0, "cmb_jsd": 0.0, "ooc_n": 0, "ooc_ag": 0, "ooc_jsd": 0.0}
    idx = 0

    def start_slot(si: int) -> dict[str, Any] | None:
        nonlocal idx
        if idx >= len(todo_seeds):
            return None
        s = todo_seeds[idx]
        idx += 1
        f = hosts[si].reset(seed=seed_to_wire(s), characters=(cid,), ascension=10, flags=STUDENT_RESET_FLAGS)
        return {
            "seed": s,
            "frame": f,
            "f_t": None,
            "s_cb": make_student_cycle_ban(vocab),
            "t_cb": make_teacher_cycle_ban(vocab, t_tok.config) if t_tok is not None else None,
            "dec": 0,
        }

    def advance_all_slots(slots: list[dict[str, Any] | None]) -> list[int]:
        """Advance ALL active slots in parallel (`pipelined_step_hosts`) until every active slot
        is at a multi-action (`n_actions >= 2`) observation, then batch-encode with `encode_batch`."""
        while True:
            # 1) Finish completed/capped episodes
            for si in range(len(slots)):
                st = slots[si]
                if st is None:
                    continue
                f = st["frame"]
                if (not f.is_obs) or st["dec"] >= 3000:
                    res = Result(f.result).name.lower() if not f.is_obs else "cap"
                    ep_rec = {
                        "char": ch,
                        "seed": st["seed"],
                        "win": res == "win",
                        "result": res,
                        "floor": int(f.gvals[G.TOTAL_FLOOR]),
                        "decisions": st["dec"],
                    }
                    episodes.append(ep_rec)
                    if jsonl_fh is not None:
                        jsonl_fh.write(json.dumps(ep_rec) + "\n")
                        jsonl_fh.flush()
                    slots[si] = start_slot(si)

            # 2) Pipelined auto-step for any 1-action frames WITHOUT clearing CycleBan (fixes O-P1-1!)
            auto_acts: list[tuple[int, int]] = []
            auto_sids: list[int | None] = []
            for si, st in enumerate(slots):
                if st is None:
                    continue
                f = st["frame"]
                if int(f.n_actions) < 2:
                    ss_tmp = s_tok.encode(f)
                    st["s_cb"].observe(f, ss_tmp)
                    st["s_cb"].record(f, 0)
                    if t_tok is not None and st["t_cb"] is not None:
                        f_t = f if shared_enc else strip_frame_for_teacher(f, t_tok.config)
                        ts_tmp = ss_tmp if shared_enc else t_tok.encode(f_t)
                        st["t_cb"].observe(f_t, ts_tmp)
                        st["t_cb"].record(f_t, 0)
                    st["dec"] += 1
                    auto_acts.append((si, 0))
                    auto_sids.append(f.step_id)

            if auto_acts:
                nxt = pipelined_step_hosts(hosts, auto_acts, auto_sids)
                for si, res_f in nxt.items():
                    if isinstance(res_f, Exception):
                        slots[si] = start_slot(si)
                    else:
                        slots[si]["frame"] = res_f  # type: ignore[index]
                continue

            active = [si for si, st in enumerate(slots) if st is not None]
            if not active:
                return []

            # 3) Batch-encode all active slots in ONE call (`encode_batch` + `ss==ts` dedup!)
            s_frames = [slots[si]["frame"] for si in active]  # type: ignore[index]
            s_samples = s_tok.encode_batch(s_frames).samples()
            for j, si in enumerate(active):
                st = slots[si]
                assert st is not None
                st["s_cb"].observe(s_frames[j], s_samples[j])
                st["ss"] = s_samples[j]

            if t_tok is not None:
                if shared_enc:
                    for j, si in enumerate(active):
                        st = slots[si]
                        assert st is not None
                        st["f_t"] = s_frames[j]
                        if st["t_cb"] is not None:
                            # Use copy of Sample so teacher CycleBan history stays independent
                            ts_j = Sample(
                                s_samples[j].types, s_samples[j].raw, s_samples[j].rel, s_samples[j].edges,
                                s_samples[j].cond, s_samples[j].counts, s_samples[j].history.copy(), s_samples[j].ban_cards,
                            )
                            st["t_cb"].observe(s_frames[j], ts_j)
                            st["ts"] = ts_j
                        else:
                            st["ts"] = s_samples[j]
                else:
                    t_frames = [strip_frame_for_teacher(f, t_tok.config) for f in s_frames]
                    t_samples = t_tok.encode_batch(t_frames).samples()
                    for j, si in enumerate(active):
                        st = slots[si]
                        assert st is not None
                        st["f_t"] = t_frames[j]
                        if st["t_cb"] is not None:
                            st["t_cb"].observe(t_frames[j], t_samples[j])
                        st["ts"] = t_samples[j]

            return active

    try:
        slots: list[dict[str, Any] | None] = [start_slot(si) for si in range(len(hosts))]
        with torch.inference_mode():
            while True:
                active = advance_all_slots(slots)
                if not active:
                    break

                s_list = [slots[si]["ss"] for si in active]  # type: ignore[index]
                sb = s_tok.collate(s_list, pin_memory=(dev.type == "cuda"))
                sb_d = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in sb.items()}
                if use_packed:
                    B_e, T_e = sb["tok_mask"].shape
                    A_e = sb["act_mask"].shape[1]
                    meta_e = precompute_packed_meta(
                        s_list, T_e, A_e,
                        g_in_combat_slot=student._g_in_combat,
                        promote_powers=student.cfg.promote_powers,
                        pin_memory=(dev.type == "cuda"),
                    ).to(dev)
                    s_logits, s_logp, _ = forward_student_packed(
                        student, sb_d, meta=meta_e, bf16=use_bf16, apply_cycle_ban=True,
                        varlen_mode="auto", split_heads_by_combat=True,
                    )
                else:
                    s_logits = student.policy(sb_d, bf16=use_bf16, apply_cycle_ban=True)
                    s_logp = torch.log_softmax(s_logits.float(), dim=-1)
                s_legal = apply_cycle_ban_mask(sb_d["act_mask"], sb_d.get("history"))

                if t_net is not None and t_tok is not None:
                    t_list = [slots[si]["ts"] for si in active]  # type: ignore[index]
                    na_list = [int(slots[si]["frame"].n_actions) for si in active]  # type: ignore[index]
                    if t_runner is not None:
                        t_logits = t_runner(t_list)
                    else:
                        tb = t_tok.collate(t_list)
                        tb_d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in tb.items()}
                        t_logits = t_net(tb_d)["logits"].float()
                    A_t = int(t_logits.shape[1])
                    A_s = int(s_logits.shape[1])
                    A_cmp = min(A_t, A_s)
                    t_legal = build_legal_mask(t_list, na_list, A_t, dev)
                    t_probs = teacher_probs_from_logits_nosync(t_logits, t_legal)

                    s_arg = torch.argmax(s_logits, dim=-1).cpu().numpy()
                    t_arg = torch.argmax(t_probs, dim=-1).cpu().numpy()
                    is_cmb_arr = [int(slots[si]["frame"].gvals[G.IN_COMBAT]) != 0 for si in active]  # type: ignore[index]
                    is_cmb_t = torch.tensor(is_cmb_arr, dtype=torch.bool, device=dev)
                    _, jsd_batch, _, _ = compute_native_jsd_loss_nosync(
                        s_logp[:, :A_cmp], t_probs[:, :A_cmp], (s_legal[:, :A_cmp] & t_legal[:, :A_cmp]), is_cmb_t,
                    )
                    jsd_np = jsd_batch.detach().cpu().numpy()
                    for j, is_cmb in enumerate(is_cmb_arr):
                        jv = float(jsd_np[j])
                        ag = int(s_arg[j] == t_arg[j])
                        if is_cmb:
                            ag_stats["cmb_n"] += 1
                            ag_stats["cmb_ag"] += ag
                            ag_stats["cmb_jsd"] += jv
                        else:
                            ag_stats["ooc_n"] += 1
                            ag_stats["ooc_ag"] += ag
                            ag_stats["ooc_jsd"] += jv

                chosen = torch.argmax(s_logits, dim=-1).cpu().numpy()
                step_acts: list[tuple[int, int]] = []
                step_sids: list[int | None] = []
                for j, si in enumerate(active):
                    st = slots[si]
                    assert st is not None
                    act = int(chosen[j])
                    f = st["frame"]
                    st["s_cb"].record(f, act)
                    if st["t_cb"] is not None and st["f_t"] is not None:
                        st["t_cb"].record(st["f_t"], act)
                    st["dec"] += 1
                    step_acts.append((si, act))
                    step_sids.append(f.step_id)

                # Pipelined parallel step across all active hosts!
                nxt = pipelined_step_hosts(hosts, step_acts, step_sids)
                for si, res_f in nxt.items():
                    if isinstance(res_f, Exception):
                        slots[si] = start_slot(si)
                    else:
                        slots[si]["frame"] = res_f  # type: ignore[index]
    finally:
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass
        if t_runner is not None:
            del t_runner

    by_seed = {ep["seed"]: ep for ep in episodes}
    ordered = [by_seed[s] for s in seeds if s in by_seed]
    wins = sum(1 for ep in ordered if ep["win"])
    n = len(ordered)
    lo, hi = wilson_ci(wins, n)
    out: dict[str, Any] = {
        "wins": wins,
        "n": n,
        "win_rate": round(wins / max(1, n), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "episodes": ordered,
    }
    if teacher_ckpt is not None:
        out["teacher_agreement"] = {
            "combat_n": ag_stats["cmb_n"],
            "combat_agree": round(ag_stats["cmb_ag"] / max(1, ag_stats["cmb_n"]), 4),
            "combat_jsd": round(ag_stats["cmb_jsd"] / max(1, ag_stats["cmb_n"]), 5),
            "ooc_n": ag_stats["ooc_n"],
            "ooc_agree": round(ag_stats["ooc_ag"] / max(1, ag_stats["ooc_n"]), 4),
            "ooc_jsd": round(ag_stats["ooc_jsd"] / max(1, ag_stats["ooc_n"]), 5),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Parallel Native SpireHost Evaluator for SpireToE2EStudent")
    ap.add_argument("--mode", default="sh_eval", choices=("sh_eval",))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="native_student")
    ap.add_argument("--teacher-dir", default=str(default_teacher_dir()))
    ap.add_argument("--vocab-dir", default=str(default_vocab_path().parent))
    ap.add_argument("--panel-dir", default=str(default_spirenet_panels_dir()))
    ap.add_argument("--panel-name", default="blind1000")
    ap.add_argument("--host-cmd", default=default_host_cmd())
    ap.add_argument("--chars", nargs="*", default=None)
    ap.add_argument("--n-seeds", type=int, default=200)
    ap.add_argument("--seed-offset", type=int, default=200)
    ap.add_argument("--envs-per-char", type=int, default=20)
    ap.add_argument("--with-teachers", action="store_true")
    ap.add_argument("--no-packed", action="store_true")
    ap.add_argument("--no-teacher-graph", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--jsonl", default="", help="Optional streaming per-episode JSONL path (enables resume!)")
    ap.add_argument("--ref-json", default="", help="Optional paired reference JSON (e.g. final_200_400_mopd13m.json) for strict per-char seed verification & Stage A Gate 2b check")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(1)
    dev = torch.device(args.device)
    use_bf16 = bool(args.bf16 and dev.type == "cuda")
    use_packed = (not bool(args.no_packed)) and (dev.type != "mps")

    vdir = Path(args.vocab_dir)
    vocab = Vocab.load(str(vdir / "vocab.json"))
    catalog = Catalog.load(str(vdir / "catalog.json"), vocab)
    s_tok = Tokenizer(vocab, make_student_tokenizer_config())

    ck = torch.load(str(args.ckpt), map_location="cpu", weights_only=True)
    s_cfg = StudentConfig.from_dict(ck["student_config"])
    student = SpireToE2EStudent(s_tok.layout, catalog, s_cfg).to(dev)
    student.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
    student.eval()

    chars = tuple(c.upper() for c in (args.chars or CHARS))
    ref_by_char: dict[str, dict[str, dict[str, Any]]] = {}
    if args.ref_json:
        ref_data = json.loads(Path(args.ref_json).read_text(encoding="utf-8"))
        for ep in ref_data.get("episodes", []):
            ref_by_char.setdefault(str(ep["char"]).upper(), {})[str(ep["seed"])] = ep

    done_by_char: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in chars}
    jsonl_fh = None
    if args.jsonl:
        jp = Path(args.jsonl)
        jp.parent.mkdir(parents=True, exist_ok=True)
        if jp.exists():
            for ln in jp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                rc = str(rec.get("char", "")).upper()
                if rc in done_by_char:
                    done_by_char[rc][str(rec["seed"])] = rec
        jsonl_fh = jp.open("a", encoding="utf-8")

    by_char: dict[str, Any] = {}
    t0 = time.time()
    try:
        for ch in chars:
            t_ch = time.time()
            panel = json.loads((Path(args.panel_dir) / f"{ch}-a10-{args.panel_name}.json").read_text(encoding="utf-8"))
            seeds = panel["seeds"][args.seed_offset : args.seed_offset + args.n_seeds]
            if ref_by_char:
                ref_c = ref_by_char.get(ch, {})
                missing = [s for s in seeds if s not in ref_c]
                assert not missing, f"Strict per-char seed pairing FAILED for {ch}: {len(missing)}/{len(seeds)} missing in {args.ref_json}"
            t_ckpt = (Path(args.teacher_dir) / TEACHER_FILENAMES[ch]) if args.with_teachers else None
            res = eval_char(
                ch, seeds, student, s_tok, vocab, catalog, args.host_cmd,
                args.envs_per_char, dev, use_bf16, use_packed, (not args.no_teacher_graph), t_ckpt,
                done_by_seed=done_by_char[ch], jsonl_fh=jsonl_fh,
            )
            by_char[ch] = res
            ta_str = ""
            if "teacher_agreement" in res:
                ta = res["teacher_agreement"]
                ta_str = f" | cmb_ag={100*ta['combat_agree']:.1f}% (jsd={ta['combat_jsd']:.4f}) ooc_ag={100*ta['ooc_agree']:.1f}% (jsd={ta['ooc_jsd']:.4f})"
            print(
                f"[eval-native] {ch:11s}: {res['wins']}/{res['n']} = {100*res['win_rate']:.2f}% "
                f"{res['ci95']} ({time.time()-t_ch:.1f}s){ta_str}",
                flush=True,
            )
    finally:
        if jsonl_fh is not None:
            jsonl_fh.close()

    tot_w = sum(v["wins"] for v in by_char.values())
    tot_n = sum(v["n"] for v in by_char.values())
    lo, hi = wilson_ci(tot_w, tot_n)
    all_episodes = [ep for ch in chars for ep in by_char[ch]["episodes"]]
    out: dict[str, Any] = {
        "tag": args.tag,
        "ckpt": str(args.ckpt),
        "panel": f"{args.panel_name}[{args.seed_offset}:{args.seed_offset + args.n_seeds}]",
        "reset_flags": STUDENT_RESET_FLAGS,
        "device": str(dev),
        "packed": use_packed,
        "wall_s": round(time.time() - t0, 1),
        "overall": {"n": tot_n, "wins": tot_w, "win_rate": round(tot_w / max(1, tot_n), 4), "ci95": [round(lo, 4), round(hi, 4)]},
        "by_char": by_char,
        "episodes": all_episodes,
    }
    if ref_by_char:
        paired_by_char: dict[str, Any] = {}
        b_tot = c_tot = ref_w_tot = n_tot = 0
        min_char_delta_pp = 999.0
        for ch in chars:
            ref_c = ref_by_char[ch]
            b = c = rw = sw = nn = 0
            for ep in by_char[ch]["episodes"]:
                re = ref_c[ep["seed"]]
                s_w = bool(ep["win"])
                r_w = bool(re["win"])
                sw += int(s_w)
                rw += int(r_w)
                nn += 1
                if s_w and not r_w:
                    b += 1
                elif r_w and not s_w:
                    c += 1
            d_pp = 100.0 * (sw - rw) / max(1, nn)
            min_char_delta_pp = min(min_char_delta_pp, d_pp)
            paired_by_char[ch] = {
                "n": nn,
                "student_wins": sw,
                "ref_wins": rw,
                "student_wr": round(sw / max(1, nn), 4),
                "ref_wr": round(rw / max(1, nn), 4),
                "delta_pp": round(d_pp, 2),
                "mcnemar_b": b,
                "mcnemar_c": c,
            }
            b_tot += b
            c_tot += c
            ref_w_tot += rw
            n_tot += nn
        ov_delta_pp = 100.0 * (tot_w - ref_w_tot) / max(1, n_tot)
        gate_2b_ok = (ov_delta_pp >= -3.0) and (min_char_delta_pp >= -8.0)
        out["paired_vs_ref"] = {
            "ref_json": str(args.ref_json),
            "n_paired": n_tot,
            "student_wins": tot_w,
            "ref_wins": ref_w_tot,
            "student_wr": round(tot_w / max(1, n_tot), 4),
            "ref_wr": round(ref_w_tot / max(1, n_tot), 4),
            "overall_delta_pp": round(ov_delta_pp, 2),
            "min_char_delta_pp": round(min_char_delta_pp, 2),
            "mcnemar_b": b_tot,
            "mcnemar_c": c_tot,
            "stage_a_gate_2b_passed": gate_2b_ok,
            "by_char": paired_by_char,
        }
        print(
            f"[eval-native] PAIRED vs REF: student={100*tot_w/max(1,n_tot):.2f}% vs ref={100*ref_w_tot/max(1,n_tot):.2f}% "
            f"(delta={ov_delta_pp:+.2f}pp, min_char_delta={min_char_delta_pp:+.2f}pp, b={b_tot}, c={c_tot}) "
            f"STAGE_A_GATE_2B={gate_2b_ok}",
            flush=True,
        )
    if args.with_teachers:
        cmb_n = sum(v["teacher_agreement"]["combat_n"] for v in by_char.values())
        ooc_n = sum(v["teacher_agreement"]["ooc_n"] for v in by_char.values())
        cmb_ag = sum(v["teacher_agreement"]["combat_agree"] * v["teacher_agreement"]["combat_n"] for v in by_char.values())
        ooc_ag = sum(v["teacher_agreement"]["ooc_agree"] * v["teacher_agreement"]["ooc_n"] for v in by_char.values())
        cmb_jsd = sum(v["teacher_agreement"]["combat_jsd"] * v["teacher_agreement"]["combat_n"] for v in by_char.values())
        ooc_jsd = sum(v["teacher_agreement"]["ooc_jsd"] * v["teacher_agreement"]["ooc_n"] for v in by_char.values())
        out["teacher_agreement"] = {
            "combat_n": cmb_n,
            "combat_agree": round(cmb_ag / max(1, cmb_n), 4),
            "combat_jsd": round(cmb_jsd / max(1, cmb_n), 5),
            "ooc_n": ooc_n,
            "ooc_agree": round(ooc_ag / max(1, ooc_n), 4),
            "ooc_jsd": round(ooc_jsd / max(1, ooc_n), 5),
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[eval-native] OVERALL: {tot_w}/{tot_n} = {100*out['overall']['win_rate']:.2f}% [{100*lo:.2f}%, {100*hi:.2f}%] wall={out['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
