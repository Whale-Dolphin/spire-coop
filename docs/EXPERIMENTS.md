# Exploration History & Intermediate Benchmarks

This note archives earlier intermediate exploration runs, zero-shot baselines, and lessons learned that led to the current `spire-coop` recipes. For the latest headline single-player and multiplayer win rates, see [`README.md`](../README.md).

All evaluations below were run on **Ascension 10** using the real C# `SpireHost` engine.

---

## 1. Intermediate Multiplayer Exploration Runs (1–4 Seats, `n=200` Paired Seeds / Seat Count)

| Run / Checkpoint | 1-Seat (`s1`) | 2-Seat (`s2`) | 3-Seat (`s3`) | 4-Seat (`s4`) | Key Takeaway |
|---|---:|---:|---:|---:|---|
| Solo 41M Student (zero-shot) | 86.0% | 30.0% | — | 37.4% | Solo base struggles out-of-the-box in multi-seat combat |
| Solo B2 12.3M Student (zero-shot) | 83.5% | 39.0% | 35.2% | 32.0% | Stronger solo base still drops ~45–51 pp in 2–4p |
| M1 Multi-Seat Distillation (4M, `comm_on`) | 79.0% | 47.2% | 51.0% | 61.5% | +8.2 / +15.8 / +29.5 pp over zero-shot solo B2 |
| M2 CTDE PPO Run 2 (`T=0.5`, WAIT enabled, partial resume) | 77.0% | 47.5% | — | — | Confirmed lowering sampling temperature avoids rollout collapse |
| M2 CTDE PPO Run 3 (`1M`–`2M`, WAIT enabled) | 80.5% | 42.0% | — | 57.8% | Motivated porting the SpireNet v2.0 PPO recipe (~5× faster learner) |

## 2. Intermediate Solo Base Runs (`blind1000[200:400]`, 6 Characters × 200 Seeds = 1,200 Runs)

| Run / Checkpoint | Overall | Ironclad | Silent | Defect | Regent | Necrobinder | Fool |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unified Solo Student Stage B (41M MOPD, 70.6M) | 81.08% | 88.5% | 87.5% | 87.0% | 80.5% | 78.5% | 64.5% |
| Unified Solo Student B2 (`b2f40` 12.3M, 70.6M) | **82.25%** | **92.0%** | 84.5% | 85.0% | 82.5% | 79.5% | **70.0%** |

## 3. Lessons Learned (Approaches Not Kept in Code)

- **High-temperature solo/co-op PPO (`T=1.0` or `T=0.5` on flat SFT logits)**: caused rollout win rates to collapse by 20–35 pp and degraded greedy win rate. Resolved by calibrating low per-head sampling temperature (`T_combat`, `T_ooc`) so rollout win rate stays close to greedy.
- **Full-game binary `{0, 1}` fork GRPO / multi-world relabeling**: suffered from an information-theoretic SNR floor (~14 pp SE at 8 worlds) at high win rates and degenerated into global sharpening. Key lessons were incorporated into [`docs/recipes/solo_spirenet_ppo.md`](recipes/solo_spirenet_ppo.md) and [`docs/recipes/mp_m2_spirenet_ppo.md`](recipes/mp_m2_spirenet_ppo.md).
