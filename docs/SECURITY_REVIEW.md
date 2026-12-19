# Pre-Publication Security & Sanitization Review (`docs/SECURITY_REVIEW.md`)

- **Repository**: `spire-coop` (prepared for public GitHub release; not yet committed or pushed)
- **Review Date**: 2026-12-10
- **Tools Used**:
  - `gitleaks` / `trufflehog`: not installed in the local environment.
  - Custom deterministic scanner (`scripts/check_repo_hygiene.py`, also wired into `.pre-commit-config.yaml` and `tests/test_repo_hygiene.py`) + full regex & manual review across all **108 files** in the repository.

---

## 1. Executive Summary

**Status: PASS — Ready for user review before `git commit` / `git push`.**

- **0** secrets, API keys, OAuth tokens, private keys, or hardcoded bearer/proxy tokens.
- **0** personal usernames, emails, or absolute home-directory paths (`/Users/...`, `/home/...`).
- **0** Colab session IDs (`m-s-...`) or `g4_session.txt` files.
- **0** model weight files (`.pt`, `.pth`, `.ckpt`, `.e2ew`, `.pt.zst`, `.safetensors`).
- **0** game-derived data or binaries (`catalog.json`, `vocab.json`, `fair-localization-*.json`, `.dll`, `.exe`, `.pck`, `host/out/`).
- **0** training outputs (`g4_outputs/`, `.jsonl`, `.log`, `.pid`, datasets, `__pycache__`).
- **0** files exceeding the 5 MiB limit (largest file in the repository is `tests/multiplayer/test_mp_m2_readiness.py` at **190.3 KiB**).

---

## 2. Detailed Scan Results

| Category | Pattern / Rule | Matches Found | Disposition |
|---|---|---:|---|
| **Secrets & API Keys** | `sk-`, `gh[pousr]_`, `AIza`, `ya29.`, `wandb_v1_`, `AKIA`, `BEGIN ... PRIVATE KEY` | **0** | Clean |
| **Auth / Proxy Tokens** | `X-Colab-Runtime-Proxy-Token`, `Authorization`, `Bearer`, `proxy_token`, `access_token` | **18** (in 4 files) | **Verified benign**: all 18 hits are defensive log-redaction regexes (`_REDACT_RE` in `infra/g4/{mp_m1_boot,mp_m2_boot,solo_ppo_boot}.py`) and their documentation in `infra/g4/README.md`. No real token values exist anywhere. |
| **Personal Username / Home Paths** | `/Users/<name>`, `/home/<name>`, author username | **0** | Clean (all 93 legacy source files with hardcoded local paths were rewritten to `spire_coop.config` env/CLI resolution or placeholders). |
| **Emails** | RFC-style email addresses | **0** | Clean |
| **Colab Session IDs** | `m-s-[a-z0-9]+`, `g4_session.txt` | **0** | Clean (`g4_session.txt` excluded and blocked in `.gitignore` + hygiene check). |
| **W&B Config / Keys** | `wandb` references | **2** | **Verified benign**: `.gitignore` entries `wandb/` and `.wandb/`. All trainers default `WANDB_MODE=disabled`. |
| **Remote `/content/...` Paths** | `/content/...` | **24** | **Verified configurable**: remote Colab staging defaults in `infra/g4/*` are parameterized via `SPIRE_COOP_REMOTE_BASE` (default `/content/spire_coop`); remaining hits are example CLI flags in `docs/recipes/`. |
| **Weights & Checkpoints** | `*.pt`, `*.e2ew`, `*.pt.zst`, `*.safetensors`, `checkpoints/`, `weights/` | **0** | Blocked by `.gitignore`, `.pre-commit-config.yaml`, `scripts/check_repo_hygiene.py`, and `tests/test_repo_hygiene.py`. |
| **Game Assets & Binaries** | `catalog.json`, `vocab.json`, `*.dll`, `*.exe`, `*.pck`, `host/out/` | **0** | Blocked by `.gitignore` and `scripts/check_repo_hygiene.py`. Frozen seed panels in `configs/panels/` were verified to contain integer RNG seeds and character names only (no game assets or catalog entries). |
| **File Size Limit (5 MiB)** | `size > 5,242,880 B` | **0** | Max file size is 190.3 KiB. |

---

## 3. Sanitization Actions Taken During Migration

1. **Centralized path configuration (`src/spire_coop/config.py`)**: Replaced every hardcoded local workspace path across all 32 migrated production modules and 9 migrated test files with environment-variable and CLI-driven resolution (`SPIRE_ROOT`, `SPIRE_HOST_CMD`, `SPIRE_VOCAB`, `SPIRE_CATALOG`, `SPIRE_TEACHER_DIR`, `SPIRE_SOLO_CKPT`, `SPIRE_MP_CKPT`, `SPIRE_OUTPUT_DIR`). See `configs/paths.example.env`.
2. **Removed all `sys.path.insert` monorepo hacks**: Every module imports cleanly via `spire_coop.*` and external `spire.*`, with zero references to legacy `mopd_sh` or local workspace paths.
3. **Parameterized `infra/g4/` orchestration**: Replaced hardcoded local conda/venv binary paths, workspace paths, and packaging directories in `mp_m1_boot.py`, `mp_m2_boot.py`, `solo_ppo_boot.py`, `keepalive_guard.py`, `pack_g4_bundle.sh`, `setup_g4_linux.sh`, and `run_spirehost_linux.sh` with `COLAB_CLI`, `PYTHON_BIN`, `SPIRE_ROOT`, `SPIRE_COOP_REMOTE_BASE`, and `SPIRE_OUTPUT_DIR`.
4. **Sanitized documentation (`docs/`)**: Stripped all `file:///Users/...` links, local virtual environment paths, internal session names, and personal Colab compute-unit account balances from all migrated design docs, recipes, and reports.
5. **Automated pre-commit & pytest guardrails**:
   - `.gitignore` explicitly blocks all weight formats, game-derived JSONs/DLLs, SpireHost build outputs, datasets, logs, pids, and `.env` files.
   - `scripts/check_repo_hygiene.py` enforces the full denylist, 5 MiB cap, and secret/PII regex rules on every tracked and non-ignored file.
   - Wired into `.pre-commit-config.yaml` and `tests/test_repo_hygiene.py`.

---

## 4. Residual Notes for Maintainers Before Pushing

- Install `pre-commit` (`pre-commit install`) or run `python3 scripts/check_repo_hygiene.py` before every commit/push.
- Never commit `configs/*.env` (only `configs/paths.example.env` is tracked) or any checkpoint/catalog/trace file.
- If `gitleaks` or `trufflehog` is installed later or enabled in GitHub Actions, run it once on the initial commit before flipping the repository to Public as defense-in-depth.
