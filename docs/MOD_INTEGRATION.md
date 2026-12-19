# Multiplayer AI Mod Integration Guide

> **Status**: Implemented & Mac-verified (C# `Sts2AiMp.Mod` + Python `spire-coop-mod-server` Protocol v1).
> **Windows Install & Live Test Guide (中文)**: See [MOD_INSTALL_WINDOWS_ZH.md](MOD_INSTALL_WINDOWS_ZH.md) for step-by-step Windows setup, Mac packaging (`scripts/package_mod_for_windows.sh`), and live verification.
> **Scope**: Defines the contract between the in-game C# mod (`mod/Sts2AiMp.Mod`, running virtual teammate clients) and the local Python `spire_coop.mod_bridge.server` (`spire-coop-mod-server`) service.

---

## 1. High-Level Architecture

```text
┌─────────────────────────────────────────────┐
│  Slay the Spire 2 Game Process (C# Mod)     │
│  ┌───────────────────────────────────────┐  │
│  │ Virtual AI Teammate / Advisor Client  │  │
│  │  • Extracts live game state via       │  │
│  │    SpireHost ObsEncoder (fair views)  │  │
│  │  • Sends binary Frame + seat metadata │  │
│  └──────────────────┬────────────────────┘  │
└─────────────────────┼───────────────────────┘
                      │ Local IPC (AF_UNIX / loopback TCP)
                      ▼
┌─────────────────────────────────────────────┐
│  spire-coop Inference Sidecar (Python)      │
│  ┌───────────────────────────────────────┐  │
│  │ CoopPolicy (`spire_coop.inference`)   │  │
│  │  • Ego-frame rotation (viewer -> 0)   │  │
│  │  • comm_on / comm_off private screens │  │
│  │  • WAIT action + deadlock guard       │  │
│  │  • Per-seat CycleBan                  │  │
│  │  • Returns PolicyDecision (act+probs) │  │
│  └───────────────────────────────────────┘  │
└─────────────────────────────────────────────┘
```

### Design Principles

1. **Fairness by construction**: The encoder only exposes information visible to the player clients (TEAM public view + optional `comm_on` teammate private screens). Draw-pile order, RNG seeds, and unrevealed rewards are never encoded.
2. **Model-driven coordination (no hardcoded wait timers)**: Instead of fixed sleep timers (e.g. "always wait 10s"), the AI chooses the learned `WAIT` action in combat when it wants a human teammate to act first, and re-evaluates automatically whenever a teammate plays a card or ends their turn.
3. **Graceful fallback when teammate private screens are unavailable**: `MultiSeatSpireStudent` is trained with 75% `comm_on` / 25% `comm_off`. If the mod cannot read a human teammate's private card-reward/shop/event screen (e.g., human has not opened the screen or client doesn't sync it), pass `comm_enabled=False` and the model degrades smoothly.

---

## 2. Python Policy API Contract (`spire_coop.inference`)

### Loading a Policy

```python
from spire_coop.inference import CoopPolicy, PolicyConfig

cfg = PolicyConfig(
    device="cpu",              # or "cuda" / "mps"
    comm_enabled=True,         # default communication switch
    enable_wait=True,          # enable combat WAIT action (multiplayer checkpoints only)
    temperature=0.0,           # 0.0 = greedy argmax (recommended for deployment)
    use_cycle_ban=True,        # prevents degenerate loops and dominated potion discards
    wait_logit_bias_override=None,  # optional runtime override to tune WAIT aggressiveness
    top_k=5,                   # number of ranked candidates returned for UI overlays
)

policy = CoopPolicy.from_checkpoint(
    ckpt_path="/path/to/mp_student_ema.pt",
    vocab_dir="/path/to/spirenet/host/vocab",
    config=cfg,
)
cycle_bans = [policy.new_cycle_ban() for _ in range(n_seats)]
```

### Querying From a Raw SpireHost `Frame` (Primary Mod Entrypoint)

```python
decision = policy.predict_frame(
    frame=raw_spirehost_frame,         # spire.proto.Frame decoded from ObsEncoder wire bytes
    acting_seat=ai_seat_index,         # absolute seat index [0..n_seats-1]
    n_seats=total_seats,               # 1, 2, 3, or 4
    legal_host_actions=None,           # optional explicit action index subset; defaults to acting_seat's actions
    frame_is_ego=False,                # False = CoopPolicy automatically rotates viewer -> seat 0
    comm_enabled=True,                 # per-call override (True if teammate private screens available)
    enable_wait=True,                  # per-call override
    wait_legal=is_combat_and_teammate_can_act,
    waiting_rel_seats=(False, True),   # relative seat waiting flags (index 0 = self)
    wait_streak=current_wait_streak,   # consecutive WAITs by this seat since last state change
    comm_options=teammate_priv_opts,   # list[CommPrivateOption] when comm_enabled=True
    cycle_ban=cycle_bans[ai_seat_index],
)
```

### Return Schema (`PolicyDecision`)

| Field | Type | Meaning |
|---|---|---|
| `action_index` | `int` | Selected action index in `[0..n_host_actions-1]` (or `n_host_actions` when `is_wait=True`). |
| `host_action_index` | `int \| None` | Index into the original `raw_spirehost_frame.actions` table (`None` when `is_wait=True`). |
| `is_wait` | `bool` | `True` if the AI selected `WAIT` — mod should NOT send a game action and instead wait for a teammate action/end-turn event. |
| `probs` | `np.ndarray` (`float32`) | Masked softmax probability distribution over all legal actions (plus `WAIT` slot if `wait_legal=True`). |
| `logits` | `np.ndarray` (`float32`) | Raw (CycleBan-masked) policy logits. |
| `top_k` | `tuple[ActionCandidate, ...]` | Ranked top-k actions with `(action_index, host_action_index, is_wait, prob, logit)` for advisor UI overlays. |
| `comm_enabled` | `bool` | Effective communication mode used for this decision. |
| `wait_legal` | `bool` | Effective WAIT legality used for this decision. |

---

## 3. `WAIT` Deadlock Prevention Rule (Mod Side)

The mod MUST enforce the same single hard rule used during training:

- `wait_legal` is `True` **only** during combat when `n_seats > 1` AND **at least one other alive seat has not yet ended their turn and is not currently waiting** AND `wait_streak < max_wait_streak` (e.g. 64).
- If all other alive teammates are waiting or have ended their turn, pass `wait_legal=False` (the AI must play a card, use a potion, or end its turn).
- Whenever ANY seat executes a real game action (card/potion/end-turn), reset all seats' `waiting` flags and `wait_streak` to `0`, and re-query any waiting AI seat.

---

## 4. `comm` Mode Details

When `comm_enabled=True`:
- Populate `comm_options` (`list[CommPrivateOption]`) with each teammate's currently visible private screen offers (card rewards, shop items, rest options, event choices), indexed by **relative seat** (`rel_seat = (teammate_abs - acting_seat) % n_seats`, so `1..n_seats-1`).
- Note that `MAP`, `TREASURE`, and `SHARED_EVENT` votes already travel inside the standard SpireHost `Frame` (`MAP_NODES.FLAGS` and `OPTIONS.FLAGS` vote bits) and are automatically rotated by `canonicalize_frame_for_seat` regardless of `comm_enabled`.
- When private screen data is unavailable, simply pass `comm_enabled=False` and `comm_options=()`.

---

## 5. Runtime, Latency & Threading Guidelines

- **Latency**: A single `B=1` CPU forward pass of the 72.5M `MultiSeatSpireStudent` takes ~15–40 ms on modern Apple Silicon / desktop x86-64 CPUs (and < 3 ms on CUDA), well within interactive human-coop turn latency.
- **Thread hygiene**: Set `OMP_NUM_THREADS=1` (or `2`) in the sidecar process so PyTorch CPU inference does not starve the game process's render/audio threads.
- **Checkpoints & vocab parity**: Verify `vocab.hash` at startup (enforced automatically by `CoopPolicy.from_checkpoint`). Game patches that change card/relic/power IDs require regenerating `vocab.json` / `catalog.json` via SpireHost.
- **Sync queue dispatch**: On the C# mod side, translate `decision.host_action_index` back to the corresponding game verb (`PlayCard`, `UsePotion`, `EndTurn`, `ChooseOption`, `ChooseMapNode`, `Mend`, etc.) and enqueue it through the game's standard multiplayer action sync queue so human friends do not need any custom networking protocol.
