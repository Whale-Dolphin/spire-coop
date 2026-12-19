"""Unit & end-to-end synthetic tests for the Run 4 Final Detailed Evaluation Suite."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import random
import sys

from spire_coop.config import default_coop_panels_dir, repo_root
from spire_coop.evaluation import panels_n1000 as panels_mod
from spire_coop.evaluation import report as rep_mod

_INFRA_G4 = repo_root() / "infra" / "g4"
if str(_INFRA_G4) not in sys.path:
    sys.path.insert(0, str(_INFRA_G4))

import mp_run4_eval  # type: ignore[import-not-found]


def test_frozen_n1000_panels_verified() -> None:
    panel_dir = default_coop_panels_dir()
    res = panels_mod.verify_panels(panel_dir)
    assert res["ok"], f"Frozen n=1000 panel verification failed: {res['errors']}"
    assert res["total_unique_seeds"] == 4000
    assert res["excluded_unique_seeds"] >= 800
    for s in (1, 2, 3, 4):
        info = res["panels"][f"s{s}"]
        assert info["n_episodes"] == 1000
        assert info["unique_seeds"] == 1000
        assert info["overlap_with_excluded"] == 0
        assert info["overlap_across_seats"] == 0
        assert panels_mod.BAND_LO <= info["min_wire_int"] <= info["max_wire_int"] < panels_mod.BAND_HI


def test_stats_wilson_mcnemar_holm() -> None:
    lo, hi = rep_mod.wilson_ci(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    assert rep_mod.wilson_ci(0, 0) == (0.0, 0.0)

    assert rep_mod.exact_mcnemar(0, 0)["p_two_sided"] == 1.0
    m_sig = rep_mod.exact_mcnemar(30, 5)
    assert m_sig["p_two_sided"] < 1e-4
    assert m_sig["p_one_sided_gain"] < 1e-4
    assert m_sig["p_one_sided_drop"] > 0.999

    adj = rep_mod.holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    expected = [0.03, 0.06, 0.06, 0.02]
    for a, e in zip(adj, expected):
        assert math.isclose(a, e, rel_tol=1e-9, abs_tol=1e-9)


def _make_synthetic_suite(tmp: Path) -> Path:
    rng = random.Random(20261210)
    chars = list(rep_mod.CHARS)
    bosses = {0: "THE_KIN_BOSS", 1: "KAISER_CRAB_BOSS", 2: "TEST_SUBJECT_BOSS"}
    relics_pool = ["BURNING_BLOOD", "LANTERN", "BAG_OF_PREPARATION", "ANCHOR"]

    seeds_by_seat = {
        1: [(f"SEED_S1_{i:04d}", [chars[i % len(chars)]]) for i in range(60)],
        2: [(f"SEED_S2_{i:04d}", [chars[i % len(chars)], chars[(i + 1 + (i // 6)) % len(chars)]]) for i in range(60)],
        3: [(f"SEED_S3_{i:04d}", [chars[i % len(chars)], chars[(i + 1) % len(chars)], chars[(i + 2) % len(chars)]]) for i in range(40)],
        4: [(f"SEED_S4_{i:04d}", [chars[i % len(chars)], chars[(i + 1) % len(chars)], chars[(i + 2) % len(chars)], chars[(i + 3) % len(chars)]]) for i in range(60)],
    }

    group_specs = [
        ("run4_final", "Run 4 Final", "primary", 8.0, "on", "self", (1, 2, 3, 4), 0.72, True),
        ("m1_4m", "M1 4M (Init)", "baseline_m1", 0.0, "on", "self", (1, 2, 3, 4), 0.56, True),
        ("b2", "Solo B2 12.3M", "baseline_b2", None, "on", "self", (1, 2, 3, 4), 0.48, True),
        ("run4_mid1", "Run 4 3.0M", "milestone", 3.0, "on", "self", (1, 2, 4), 0.62, False),
        ("run4_mid2", "Run 4 6.0M", "milestone", 6.0, "on", "self", (1, 2, 4), 0.68, False),
        ("run4_final_comm_off", "Run 4 Final (comm-off)", "ablation_comm_off", None, "off", "self", (2, 4), 0.65, True),
        ("m1_4m_comm_off", "M1 4M (comm-off)", "ablation_comm_off", None, "off", "self", (2, 4), 0.52, True),
        ("run4_final_zsc_b2", "Run 4 Final + Frozen B2 (ZSC)", "zsc", None, "on", "frozen_b2", (2, 4), 0.61, True),
    ]

    manifest_groups = []
    for gid, label, role, urows_m, comm, pmode, seats_list, base_wr, with_det in group_specs:
        gdir = tmp / gid
        gdir.mkdir(parents=True, exist_ok=True)
        jfiles = []
        dfiles = []
        for ns in seats_list:
            jp = gdir / f"mp_eval_s{ns}_{gid}.jsonl"
            dp = gdir / f"mp_eval_s{ns}_{gid}.details.jsonl.gz"
            jfiles.append(str(jp.relative_to(tmp)))
            if with_det:
                dfiles.append(str(dp.relative_to(tmp)))

            lines_j = []
            lines_d = []
            for idx, (seed, lineup) in enumerate(seeds_by_seat[ns]):
                wr_eff = base_wr + (0.08 if "IRONCLAD" in lineup else 0.0) - (0.04 * (ns - 1))
                picked_hib = (idx % 3 == 0)
                if picked_hib:
                    wr_eff += 0.12
                won = rng.random() < max(0.05, min(0.95, wr_eff))
                fl = 46 if won else rng.choice([12, 16, 25, 31, 40, 46])
                deaths = [None] * ns if won else [fl] * ns
                mend_cnt = 2 if (ns > 1 and gid == "run4_final") else (4 if ns > 1 else 0)
                rec = {
                    "n_seats": ns,
                    "seed": seed,
                    "lineup": lineup,
                    "outcome": "win" if won else "loss",
                    "floor": fl,
                    "seat_death_floors": deaths,
                    "decisions": 800 * ns,
                    "comm_enabled": comm == "on",
                    "partner_mode": pmode,
                    "wait_actions": 0,
                    "wait_legal_decisions": 0,
                    "combat_decisions": 500 * ns,
                    "rest_decisions": 12 * ns,
                    "mend_actions": mend_cnt,
                    "mend_target_hp_ratios": [0.42] * mend_cnt,
                    "treasure_rounds": 3 if ns > 1 else 0,
                    "treasure_collisions": 1 if (ns > 1 and idx % 3 == 0) else 0,
                    "potion_self_uses": 4,
                    "potion_ally_uses": 2 if ns > 1 else 0,
                    "potion_enemy_uses": 1,
                    "pre_vuln_attack_waste_num": 1,
                    "pre_vuln_attack_waste_den": 10,
                    "vuln_order_yield_num": 7 if gid == "run4_final" else 5,
                    "vuln_order_yield_den": 10,
                    "fresh_vuln_play_num": 6 if gid == "run4_final" else 4,
                    "fresh_vuln_play_den": 10,
                    "fresh_weak_play_num": 5,
                    "fresh_weak_play_den": 10,
                    "team_buff_target_valid_num": 8,
                    "team_buff_target_valid_den": 10,
                    "ally_target_prob_spreads": [0.22, 0.35] if ns > 1 else [],
                    "mp_only_reward_offers": 3 if ns > 1 else 0,
                    "mp_only_reward_picked": 1 if (ns > 1 and picked_hib) else 0,
                    "mp_only_cards_played": 4 if (ns > 1 and picked_hib) else 0,
                }
                lines_j.append(json.dumps(rec))

                if with_det:
                    act_0 = 2 if fl >= 35 else (1 if fl >= 18 else 0)
                    boss_encs = []
                    for a in range(0, act_0 + 1):
                        if a < act_0 or won:
                            boss_encs.append({"act": a, "fl": 16 if a == 0 else (31 if a == 1 else 46), "boss": bosses[a], "enemies": [bosses[a]], "passed": True})
                        elif fl in (16, 31, 46):
                            boss_encs.append({"act": a, "fl": fl, "boss": bosses[a], "enemies": [bosses[a]], "passed": False})
                    is_boss_death = (not won) and (fl in (16, 31, 46))
                    killer = None if won else (bosses[act_0] if is_boss_death else "SLAVERS")
                    det = {
                        "idx": idx,
                        "n_seats": ns,
                        "seed": seed,
                        "lineup": lineup,
                        "outcome": rec["outcome"],
                        "won": won,
                        "final_floor": fl,
                        "final_act": act_0,
                        "card_rewards": [
                            {
                                "fl": 3,
                                "act": 0,
                                "s": 0,
                                "ch": lineup[0],
                                "offers": ["POMMEL_STRIKE", "HIBERNATE", "ACROBATICS"],
                                "picked": "HIBERNATE" if picked_hib else None,
                                "skipped": not picked_hib,
                                "mp_only": ["HIBERNATE"],
                            },
                            {
                                "fl": 8,
                                "act": 0,
                                "s": 0,
                                "ch": lineup[0],
                                "offers": ["SHRUG_IT_OFF", "POMMEL_STRIKE", "FADE"],
                                "picked": "SHRUG_IT_OFF",
                                "skipped": False,
                                "mp_only": ["FADE"],
                            },
                        ],
                        "mp_cards_played_names": {"HIBERNATE": 4} if (ns > 1 and picked_hib) else {},
                        "final_decks": [
                            {
                                "s": s_i,
                                "ch": ch,
                                "n_cards": 22 + s_i,
                                "n_upgraded": 5,
                                "n_curses": 1 if (not won and idx % 4 == 0) else 0,
                                "removals": 2,
                                "by_rarity": {"Basic": 6, "Common": 8, "Uncommon": 5, "Rare": 3},
                                "cards": ["STRIKE", "DEFEND", "SHRUG_IT_OFF"] + (["HIBERNATE"] if picked_hib else []),
                            }
                            for s_i, ch in enumerate(lineup)
                        ],
                        "final_relics": [
                            {"s": s_i, "ch": ch, "relics": [relics_pool[0], relics_pool[1 + (idx + s_i) % 3]]}
                            for s_i, ch in enumerate(lineup)
                        ],
                        "route_nodes": [
                            {"fl": 1, "act": 0, "room": "Monster"},
                            {"fl": 5, "act": 0, "room": "Elite"},
                            {"fl": 7, "act": 0, "room": "RestSite"},
                            {"fl": 9, "act": 0, "room": "Shop"},
                            {"fl": 11, "act": 0, "room": "Event"},
                        ],
                        "route_counts": {"Monster": 12, "Elite": 3 if won else 1, "RestSite": 5, "Shop": 3, "Event": 4, "Treasure": 2, "Boss": act_0 + 1},
                        "rest_choices": [
                            {"fl": 7, "act": 0, "s": 0, "ch": lineup[0], "opt": "HEAL", "hp_ratio": 0.30, "tgt_s": -1, "tgt_hp_ratio": None},
                            {"fl": 15, "act": 0, "s": 0, "ch": lineup[0], "opt": "SMITH", "hp_ratio": 0.85, "tgt_s": -1, "tgt_hp_ratio": None},
                            {"fl": 24, "act": 1, "s": 0, "ch": lineup[0], "opt": "MEND" if ns > 1 else "SMITH", "hp_ratio": 0.60, "tgt_s": 1 if ns > 1 else -1, "tgt_hp_ratio": 0.45 if ns > 1 else None},
                        ],
                        "potion_uses": [
                            {"fl": 16, "act": 0, "s": 0, "ch": lineup[0], "potion": "FIRE_POTION", "room": "Boss", "is_boss": True, "tgt_kind": "enemy"},
                            {"fl": 10, "act": 0, "s": 0, "ch": lineup[0], "potion": "BLOCK_POTION", "room": "Monster", "is_boss": False, "tgt_kind": "self"},
                        ],
                        "potion_discards": 1 if idx % 5 == 0 else 0,
                        "potions_unused_at_end": 1 if not won else 0,
                        "boss_encounters": boss_encs,
                        "team_death": (
                            {"fl": fl, "act": act_0, "room": "Boss" if is_boss_death else "Monster", "encounter": killer, "enemies": [killer]}
                            if killer
                            else None
                        ),
                        "seat_deaths": [
                            {"s": s_i, "ch": ch, "fl": fl, "act": act_0, "room": "Boss" if is_boss_death else "Monster", "encounter": killer, "enemies": [killer]}
                            for s_i, ch in enumerate(lineup)
                        ]
                        if not won
                        else [],
                    }
                    lines_d.append(json.dumps(det))

            jp.write_text("\n".join(lines_j) + "\n", encoding="utf-8")
            if with_det:
                with gzip.open(dp, "wt", encoding="utf-8") as gz:
                    gz.write("\n".join(lines_d) + "\n")

        manifest_groups.append(
            {
                "id": gid,
                "label": label,
                "role": role,
                "urows_m": urows_m,
                "comm": comm,
                "partner_mode": pmode,
                "jsonl_files": jfiles,
                "detail_files": dfiles,
            }
        )

    manifest = {
        "schema": "mp_run4_eval_suite/1",
        "title": "Synthetic Run 4 Final Evaluation Test",
        "primary_id": "run4_final",
        "m1_id": "m1_4m",
        "b2_id": "b2",
        "milestone_order": ["m1_4m", "run4_mid1", "run4_mid2", "run4_final"],
        "comparisons": [
            {"cand": "run4_final", "base": "m1_4m", "name": "Run 4 Final vs M1 4M"},
            {"cand": "run4_final", "base": "b2", "name": "Run 4 Final vs B2"},
            {"cand": "run4_final", "base": "run4_final_comm_off", "name": "Run 4 comm-on vs comm-off"},
            {"cand": "run4_final_zsc_b2", "base": "run4_final", "name": "Run 4 ZSC vs self"},
        ],
        "groups": manifest_groups,
    }
    mpath = tmp / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return mpath


def test_report_generator_end_to_end(tmp_path: Path) -> None:
    mpath = _make_synthetic_suite(tmp_path)
    out_dir = tmp_path / "report_out"
    rc = rep_mod.main(["--manifest", str(mpath), "--out-dir", str(out_dir), "--min-n", "30", "--plots"])
    assert rc == 0

    rep_md = (out_dir / "report.md").read_text(encoding="utf-8")
    rep_json = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))

    for heading in (
        "## 0. 一页结论摘要",
        "## 1. 胜率总览",
        "## 2. Milestone 训练曲线",
        "## 3. 按角色统计与组合协同矩阵",
        "## 4. 楼层推进、死亡分布与每幕 Boss 通过率",
        "## 5. 协作行为指标与 M1 4M 逐项差异",
        "## 6. 选牌（抓牌）与最终牌组诊断",
        "## 7. 路线、营火、遗物与药水诊断",
    ):
        assert heading in rep_md

    comps = rep_json["comparisons_holm"]
    assert len(comps) == 4
    assert comps[0]["overall"]["p_holm"] >= comps[0]["overall"]["p_two_sided"] - 1e-12

    ca = rep_json["character_analysis"]["run4_final"]
    assert set(ca["per_character"].keys()) == set(rep_mod.CHARS)
    assert any(
        ca["pair_matrix_mp"][a][b]["low_n"]
        for a in rep_mod.CHARS
        for b in rep_mod.CHARS
        if 0 < ca["pair_matrix_mp"][a][b]["n"] < 30
    )

    dd = rep_json["detailed_diagnostics"]["run4_final"]
    assert dd["available"] is True
    assert dd["n_episodes"] == 220
    assert dd["final_decks"]["mean_deck_size"] > 20
    assert any(r["card"] == "HIBERNATE" and r["is_mp_only"] for r in dd["card_draft_all"])

    tdir = out_dir / "tables"
    for fname in (
        "win_rates.csv",
        "mcnemar_holm.csv",
        "milestone_curve.csv",
        "char_stats.csv",
        "char_pair_matrix.csv",
        "card_draft_all.csv",
        "card_draft_by_char.csv",
        "card_draft_by_seat.csv",
        "relic_stats.csv",
        "boss_pass_rates.csv",
        "coop_behavior_diff.csv",
    ):
        fp = tdir / fname
        assert fp.is_file() and fp.stat().st_size > 20


def test_g4_launcher_dry_run_and_budget(tmp_path: Path) -> None:
    rc = mp_run4_eval.main(["--dry-run", "--preset", "core_3h", "--dry-run-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "manifest.json").is_file()
    assert (tmp_path / "run_mp_run4_eval_suite.sh").is_file()

    cells, _groups, _manifest = mp_run4_eval.build_eval_matrix(
        preset="core_3h",
        run4_final_ckpt="/content/r4.pt",
        m1_ckpt="/content/m1.pt",
        b2_ckpt="/content/b2.pt",
        mid_ckpts=mp_run4_eval.parse_mid_ckpts("run4_mid1:/content/m3.pt:3.0,run4_mid2:/content/m6.pt:6.0"),
    )
    est = mp_run4_eval.estimate_matrix_runtime(cells)
    assert est["hours_at_1300_dps"] <= 3.0
    assert est["hours_at_1500_dps"] <= 2.7
    assert mp_run4_eval.main(["--dry-run", "--preset", "full_n1000"]) == 0
